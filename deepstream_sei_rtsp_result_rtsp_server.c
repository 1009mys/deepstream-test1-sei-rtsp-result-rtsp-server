#define GST_USE_UNSTABLE_API

/*
 * DeepStream + SEI 삽입 + RTSP 서버
 *
 * 파이프라인 (RTSP media 내부):
 *   filesrc location=<argv[1]> ! h264parse ! nvv4l2decoder
 *      -> nvstreammux -> nvinfer -> nvv4l2h264enc
 *      -> h264parse (h264-parser-enc) [여기서 SEI 삽입]
 *      -> rtph264pay name=pay0 pt=96
 *
 * RTSP URL:
 *   rtsp://<IP>:8554/mystream
 */

#include <gst/gst.h>
#include <glib.h>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <gst/codecparsers/gsth264parser.h>
#include <gst/rtsp-server/rtsp-server.h>

#include "gstnvdsmeta.h"
#include "nvdsmeta.h"
#include "gstnvdsmeta.h"

/* UUID는 원하는 값으로 바꿔도 됨. 16바이트 고정 */
static const guint8 sei_uuid[16] = {
    0x12, 0x34, 0x56, 0x78,
    0x9a, 0xbc, 0xde, 0xf0,
    0x11, 0x22, 0x33, 0x44,
    0x55, 0x66, 0x77, 0x88
};

typedef struct {
    guint32 source_id;
    guint32 class_id;
    guint64 frame_id;
    float confidence;
    float left;
    float top;
    float width;
    float height;
} DetectionInfo;

typedef struct {
    guint64 pts;          // 이 detection이 속한 frame의 buf_pts
    guint64 seq;          // 프레임 순번 (우리가 관리)
    guint32 count;
    DetectionInfo dets[100];
} DetPacket;


typedef struct {
    GstH264NalParser *parser;

    // pts(uint64) -> DetPacket*
    GHashTable *det_map;

    // 순번 매칭용 (단일 스트림 가정)
    guint64 seq_produced;  // PGIE에서 detection 저장할 때 증가
    guint64 seq_consumed;  // SEI 삽입할 때 증가
} SeiCtx;

static guint
ptshash(gconstpointer v)
{
    const guint64* k = (const guint64*)v;
    return (guint)(*k ^ (*k >> 32));
}

static gboolean
ptseq(gconstpointer a, gconstpointer b)
{
    return *((const guint64*)a) == *((const guint64*)b);
}

static void
free_det_packet(gpointer data)
{
    DetPacket* pkt = (DetPacket*)data;
    g_free(pkt);
}

/* === SEI 삽입 pad probe (인코더 뒤 h264parse_enc src pad) === */
static GstPadProbeReturn
sei_inject_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
    SeiCtx *ctx = (SeiCtx *)user_data;
    GstBuffer *buffer;

    if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER))
        return GST_PAD_PROBE_OK;

    buffer = GST_PAD_PROBE_INFO_BUFFER (info);
    if (!buffer)
        return GST_PAD_PROBE_OK;

    GstClockTime pts = GST_BUFFER_PTS (buffer);
    g_print("[SEI] sei_inject_probe: buffer pts=%" G_GUINT64_FORMAT "\n",
            (guint64)pts);

    // ★ 순번 기반 키 생성
    guint64 seq = ctx->seq_consumed++;

    guint64 key = seq;
    DetPacket *pkt = NULL;

    if (!g_hash_table_lookup_extended (ctx->det_map, &key, NULL, (gpointer *)&pkt) ||
        !pkt || pkt->count == 0)
    {
        g_print("[SEI] no detection for seq=%" G_GUINT64_FORMAT
                " (buffer pts=%" G_GUINT64_FORMAT ")\n",
                seq, (guint64)pts);
        return GST_PAD_PROBE_OK;
    }

    g_print("[SEI] found detection for seq=%" G_GUINT64_FORMAT
            " stored_pts=%" G_GUINT64_FORMAT " count=%u\n",
            seq, (guint64)pkt->pts, pkt->count);

    buffer = gst_buffer_make_writable (buffer);
    if (!buffer)
        return GST_PAD_PROBE_OK;

    /* 1. payload 구성 (count + DetectionInfo[] ) */
    gsize payload_size = sizeof(guint32) + pkt->count * sizeof(DetectionInfo);
    guint8 *payload = g_malloc (payload_size);
    if (!payload)
        return GST_PAD_PROBE_OK;

    guint32 *count_ptr = (guint32 *)payload;
    *count_ptr = GINT32_TO_LE (pkt->count);
    memcpy (payload + sizeof(guint32),
            pkt->dets,
            pkt->count * sizeof(DetectionInfo));

    for (guint32 i = 0; i < pkt->count; i++) {
        DetectionInfo *det = &pkt->dets[i];
        g_print("[SEI] Det %u: src=%u class=%u frame_id=%" G_GUINT64_FORMAT
                " conf=%.2f bbox=(%.1f,%.1f,%.1f,%.1f)\n",
                i,
                det->source_id, det->class_id, det->frame_id,
                det->confidence,
                det->left, det->top, det->width, det->height);
    }

    /* 2. SEI 메시지 준비 */
    GstH264SEIMessage sei_msg;
    memset (&sei_msg, 0, sizeof(sei_msg));
    sei_msg.payloadType = GST_H264_SEI_USER_DATA_UNREGISTERED;

    GstH264UserDataUnregistered *udu = &sei_msg.payload.user_data_unregistered;
    memcpy (udu->uuid, sei_uuid, sizeof(sei_uuid));
    udu->data = payload;
    udu->size = (guint32)payload_size;

    GArray *sei_array = g_array_new (FALSE, FALSE, sizeof(GstH264SEIMessage));
    g_array_append_val (sei_array, sei_msg);

    /* 3. AVC용 SEI memory 생성 (nal_length_size = 4) */
    GstMemory *sei_mem = gst_h264_create_sei_memory_avc (4, sei_array);
    g_array_unref (sei_array);
    g_free (payload);

    if (!sei_mem) {
        g_printerr ("[SEI] Failed to create SEI memory (AVC)\n");
        return GST_PAD_PROBE_OK;
    }

    /* 4. parser가 SEI를 AU 안의 올바른 위치로 삽입하도록 */
    GstBuffer *out_buf =
        gst_h264_parser_insert_sei_avc (ctx->parser, 4, buffer, sei_mem);

    gst_memory_unref (sei_mem);

    if (!out_buf) {
        g_printerr ("[SEI] insert_sei_avc failed\n");
        return GST_PAD_PROBE_OK;
    }

    /* DetPacket 제거 전에 count를 로컬로 저장 */
    guint32 det_count = pkt->count;

    /* 이 프레임의 detection은 한 번 쓰고 제거 */
    g_hash_table_remove (ctx->det_map, &key);

    GST_PAD_PROBE_INFO_DATA (info) = out_buf;

    g_print("[SEI] appended (inserted): seq=%" G_GUINT64_FORMAT
            " pts=%" G_GUINT64_FORMAT " det_count=%u\n",
            seq, (guint64)pts, det_count);

    return GST_PAD_PROBE_OK;
}





/* === PGIE 뒤 pad probe: NvDsMeta → DetPacket으로 저장 === */
static GstPadProbeReturn
pgie_debug_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
    SeiCtx *ctx = (SeiCtx *)user_data;

    if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER))
        return GST_PAD_PROBE_OK;

    GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER (info);
    if (!buffer)
        return GST_PAD_PROBE_OK;

    NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buffer);
    if (!batch_meta) {
        g_print ("[PGIE probe] No NvDsBatchMeta on this buffer\n");
        return GST_PAD_PROBE_OK;
    }

    for (NvDsMetaList *l_frame = batch_meta->frame_meta_list;
         l_frame; l_frame = l_frame->next) {

        NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l_frame->data;

        guint64 pts = frame_meta->buf_pts;
        guint32 count = 0;

        DetPacket *pkt = g_new0(DetPacket, 1);
        pkt->pts = pts;

        // ★ 프레임 순번 부여
        guint64 seq = ctx->seq_produced++;
        pkt->seq = seq;

        for (NvDsMetaList *l_obj = frame_meta->obj_meta_list;
             l_obj; l_obj = l_obj->next) {

            if (count >= 100) break; // 최대 100개

            NvDsObjectMeta *obj_meta = (NvDsObjectMeta *) l_obj->data;

            DetectionInfo *det = &pkt->dets[count++];
            det->source_id  = frame_meta->source_id;
            det->class_id   = obj_meta->class_id;
            det->frame_id   = frame_meta->frame_num;  // 수신측에서 쓸 frame_id
            det->confidence = obj_meta->confidence;
            det->left       = obj_meta->rect_params.left;
            det->top        = obj_meta->rect_params.top;
            det->width      = obj_meta->rect_params.width;
            det->height     = obj_meta->rect_params.height;
        }

        pkt->count = count;

        if (pkt->count > 0) {
            guint64 *key = g_new(guint64, 1);
            *key = seq;   // ★ 키는 seq

            g_hash_table_replace(ctx->det_map, key, pkt);
            g_print("[PGIE probe] store seq=%" G_GUINT64_FORMAT
                    " pts=%" G_GUINT64_FORMAT " count=%u\n",
                    seq, (guint64)pts, pkt->count);
        } else {
            g_free(pkt);
        }
    }

    return GST_PAD_PROBE_OK;
}


static gboolean
media_bus_cb (GstBus *bus, GstMessage *msg, gpointer user_data)
{
    switch (GST_MESSAGE_TYPE (msg)) {
    case GST_MESSAGE_ERROR: {
        GError *err = NULL;
        gchar *dbg = NULL;
        gst_message_parse_error (msg, &err, &dbg);
        g_printerr("[RTSP media] ERROR from %s: %s\n",
                   GST_OBJECT_NAME(msg->src), err->message);
        if (dbg) {
            g_printerr("[RTSP media] Debug details: %s\n", dbg);
            g_free(dbg);
        }
        g_error_free(err);
        break;
    }
    case GST_MESSAGE_EOS:
        g_printerr("[RTSP media] EOS received\n");
        break;
    default:
        break;
    }
    return TRUE;
}


/* RTSP media가 생성될 때 DeepStream 파이프라인 안의 요소들을 찾아서
 * pad probe를 연결하는 콜백 */
static void
media_configure (GstRTSPMediaFactory *factory,
                 GstRTSPMedia        *media,
                 gpointer             user_data)
{
    SeiCtx *ctx = (SeiCtx *)user_data;

    GstElement *pipeline = gst_rtsp_media_get_element(media); // ref
    if (!pipeline) {
        g_printerr("media_configure: failed to get pipeline\n");
        return;
    }

    g_print("media_configure: got media pipeline %s\n",
            GST_ELEMENT_NAME(pipeline));

    /* RTSP media 파이프라인의 bus에 에러 로그 콜백 연결 */
    GstBus *bus = gst_element_get_bus(pipeline);
    if (bus) {
        gst_bus_add_watch(bus, media_bus_cb, NULL);
        gst_object_unref(bus);
    }

    /* --- PGIE (있으면 probe 달고, 없어도 에러로 치지 않기) --- */
    GstElement *pgie =
        gst_bin_get_by_name_recurse_up(GST_BIN(pipeline),
                                       "primary-nvinference-engine");
    if (!pgie) {
        g_printerr("media_configure: pgie not found (no nvinfer in this pipeline?)\n");
    } else {
        g_print("media_configure: found pgie: %s\n",
                GST_ELEMENT_NAME(pgie));
        GstPad *pgie_src_pad = gst_element_get_static_pad(pgie, "src");
        if (!pgie_src_pad) {
            g_printerr("media_configure: failed to get pgie src pad\n");
        } else {
            gst_pad_add_probe(pgie_src_pad,
                              GST_PAD_PROBE_TYPE_BUFFER,
                              pgie_debug_probe,
                              ctx,
                              NULL);
            g_print("media_configure: attached pgie_debug_probe to pgie src pad\n");
            gst_object_unref(pgie_src_pad);
        }
        gst_object_unref(pgie);
    }

    /* --- h264-parser-enc (SEI 삽입용, 여긴 꼭 필요) --- */
    GstElement *h264parser_enc =
        gst_bin_get_by_name_recurse_up(GST_BIN(pipeline),
                                       "h264-parser-enc");
    if (!h264parser_enc) {
        g_printerr("media_configure: h264-parser-enc not found (SEI 삽입 불가)\n");
        gst_object_unref(pipeline);
        return;
    } else {
        g_print("media_configure: found h264-parser-enc: %s\n",
                GST_ELEMENT_NAME(h264parser_enc));
        GstPad *h264parse_src_pad =
            gst_element_get_static_pad(h264parser_enc, "src");
        if (!h264parse_src_pad) {
            g_printerr("media_configure: failed to get h264-parser-enc src pad\n");
        } else {
            gst_pad_add_probe(h264parse_src_pad,
                              GST_PAD_PROBE_TYPE_BUFFER,
                              sei_inject_probe,
                              ctx,
                              NULL);
            g_print("media_configure: attached sei_inject_probe to h264-parser-enc src pad\n");
            gst_object_unref(h264parse_src_pad);
        }
        gst_object_unref(h264parser_enc);
    }

    gst_object_unref(pipeline);
}



#define MUXER_OUTPUT_WIDTH 1920
#define MUXER_OUTPUT_HEIGHT 1080
#define MUXER_BATCH_TIMEOUT_USEC 40000

int
main (int argc, char *argv[])
{
    int ret = 0;
    GMainLoop *loop = NULL;

    SeiCtx ctx;
    memset(&ctx, 0, sizeof(ctx));

    if (argc != 2) {
        g_printerr("Usage: %s <input.h264>\n", argv[0]);
        return -1;
    }

    /* CUDA 디바이스 정보 출력 (기존 기능 유지용) */
    int current_device = -1;
    cudaGetDevice(&current_device);
    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, current_device);
    g_print("Using CUDA device %d: %s\n", current_device, prop.name);

    gst_init(&argc, &argv);
    loop = g_main_loop_new(NULL, FALSE);
    
    ctx.parser = gst_h264_nal_parser_new();
    if (!ctx.parser) {
        g_printerr("Failed to create GstH264NalParser\n");
        ret = -1;
        goto done;
    }
        

    ctx.det_map = g_hash_table_new_full(ptshash, ptseq,
                                        g_free,  // key(guint64*)
                                        free_det_packet); // value(DetPacket*)
    if (!ctx.det_map) {
        g_printerr("Failed to create det_map\n");
        ret = -1;
        goto done;
    }

    /* RTSP 서버 생성 */
    GstRTSPServer *server = gst_rtsp_server_new();
    if (!server) {
        g_printerr("Failed to create RTSP server\n");
        ret = -1;
        goto done;
    }
    gst_rtsp_server_set_service(server, "8554"); // 포트 8554

    GstRTSPMountPoints *mounts = gst_rtsp_server_get_mount_points(server);
    if (!mounts) {
        g_printerr("Failed to get mount points\n");
        g_object_unref(server);
        ret = -1;
        goto done;
    }

    GstRTSPMediaFactory *factory = gst_rtsp_media_factory_new();
    if (!factory) {
        g_printerr("Failed to create media factory\n");
        g_object_unref(mounts);
        g_object_unref(server);
        ret = -1;
        goto done;
    }

    


    /* 파일/RTSP 공용: 입력 인자 */
    const gchar *input = argv[1];

    g_print("Input source: %s\n", input);

    /* 파일인지 RTSP 스트림인지 판단 */
    gboolean is_rtsp = g_str_has_prefix (input, "rtsp://");

    gchar *launch = NULL;

    if (is_rtsp) {
        // 라이브 소스 재송출이므로, 한 파이프라인을 모든 클라이언트가 공유
        gst_rtsp_media_factory_set_shared(factory, TRUE);

        // 라이브 스트림은 EOS로 끊지 말고 계속 유지
        gst_rtsp_media_factory_set_eos_shutdown(factory, FALSE);

        gst_rtsp_media_factory_set_suspend_mode(factory, GST_RTSP_SUSPEND_MODE_NONE);

        gst_rtsp_media_factory_set_stop_on_disconnect(factory, FALSE);

        gst_rtsp_media_factory_set_enable_rtcp (factory, TRUE);

        

        /* RTSP → DeepStream 파이프라인
         *
         * rtspsrc location=<argv[1]> ! rtph264depay ! h264parse ! nvv4l2decoder
         *    -> h264parse(인코드) → SEI 삽입 → rtph264pay
         */
        launch = g_strdup_printf(
            "( "
            // 공통 DeepStream 경로 
            "nvstreammux name=stream-muxer batch-size=1 "
            "           width=%d height=%d "
            "           batched-push-timeout=%d live-source=1 ! "
            "nvinfer name=primary-nvinference-engine "
            "        config-file-path=dstest1_pgie_config.txt ! "
            "nvv4l2h264enc name=h264-encoder bitrate=4000000 "
            "              insert-sps-pps=1 iframeinterval=15 ! "
            "h264parse name=h264-parser-enc config-interval=-1 ! "
            "video/x-h264,stream-format=avc,alignment=au ! "
            "rtph264pay name=pay0 pt=96 config-interval=1 mtu=1400 "

            // 업스트림 RTSP 입력 브랜치 
            "rtspsrc location=\"%s\" latency=100 protocols=tcp ! "
            "rtph264depay ! "
            "h264parse config-interval=-1 ! "
            "video/x-h264,stream-format=byte-stream,alignment=au ! "
            "nvv4l2decoder name=nvv4l2-decoder ! "
            "nvvideoconvert ! "
            "video/x-raw(memory:NVMM),format=NV12 ! "
            "queue ! stream-muxer.sink_0 "
            ")",
            MUXER_OUTPUT_WIDTH,
            MUXER_OUTPUT_HEIGHT,
            MUXER_BATCH_TIMEOUT_USEC,
            input
        );
        
        /*
        launch = g_strdup_printf(
            "( "
            // 공통 DeepStream 경로 
            "nvstreammux name=stream-muxer batch-size=1 "
            "           width=%d height=%d "
            "           batched-push-timeout=%d live-source=1 ! "
            "nvinfer name=primary-nvinference-engine "
            "        config-file-path=dstest1_pgie_config.txt ! "
            "nvv4l2h264enc name=h264-encoder bitrate=4000000 "
            "              insert-sps-pps=1 iframeinterval=15 ! "
            "h264parse name=h264-parser-enc config-interval=-1 ! "
            "video/x-h264,stream-format=avc,alignment=au ! "
            "tee name=t "
            "   t. ! queue ! rtph264pay name=pay0 pt=96 config-interval=1 mtu=1400 "
            "   t. ! queue ! fakesink sync=false "

            // 업스트림 RTSP 입력 브랜치 
            "rtspsrc location=\"%s\" latency=100 protocols=tcp ! "
            "rtph264depay ! "
            "h264parse config-interval=-1 ! "
            "video/x-h264,stream-format=byte-stream,alignment=au ! "
            "nvv4l2decoder name=nvv4l2-decoder ! "
            "nvvideoconvert ! "
            "video/x-raw(memory:NVMM),format=NV12 ! "
            "queue ! stream-muxer.sink_0 "
            ")",
            MUXER_OUTPUT_WIDTH,
            MUXER_OUTPUT_HEIGHT,
            MUXER_BATCH_TIMEOUT_USEC,
            input
        );
        */
        
         
    } else {
        gst_rtsp_media_factory_set_shared(factory, FALSE);
        gst_rtsp_media_factory_set_eos_shutdown(factory, TRUE);
        /* 파일 → DeepStream 파이프라인 (기존 코드) */
        launch = g_strdup_printf(
            "( "
            "filesrc location=\"%s\" ! "
            "h264parse name=h264-parser ! "
            "nvv4l2decoder name=nvv4l2-decoder ! "
            "nvvideoconvert ! "
            "video/x-raw(memory:NVMM),format=NV12 ! "
            "stream-muxer.sink_0 "
            "nvstreammux name=stream-muxer batch-size=1 width=%d height=%d "
            "batched-push-timeout=%d ! "
            "nvinfer name=primary-nvinference-engine "
            "config-file-path=dstest1_pgie_config.txt ! "
            "nvv4l2h264enc name=h264-encoder bitrate=4000000 ! "
            "h264parse name=h264-parser-enc config-interval=-1 ! "
            "video/x-h264,stream-format=avc,alignment=au ! "
            "rtph264pay name=pay0 pt=96 config-interval=1 mtu=1400 "
            ")",
            input,
            MUXER_OUTPUT_WIDTH,
            MUXER_OUTPUT_HEIGHT,
            MUXER_BATCH_TIMEOUT_USEC
        );
    }

    g_print("Launch pipeline: %s\n", launch);

    gst_rtsp_media_factory_set_launch(factory, launch);
    g_free(launch);

    /* media가 실제로 만들어질 때 probe를 연결하기 위한 콜백 */
    g_signal_connect(factory, "media-configure",
                     (GCallback)media_configure, &ctx);

    /* mount point 등록 */
    gst_rtsp_mount_points_add_factory(mounts, "/mystream", factory);
    g_object_unref(mounts);

    /* 서버 attach */
    if (gst_rtsp_server_attach(server, NULL) == 0) {
        g_printerr("Failed to attach RTSP server\n");
        g_object_unref(server);
        ret = -1;
        goto done;
    }

    g_print("RTSP stream ready at rtsp://127.0.0.1:8554/mystream\n");
    g_print("or rtsp://<this-machine-ip>:8554/mystream\n");

    g_main_loop_run(loop);

    g_print("Main loop exited, shutting down\n");

    g_object_unref(server);

done:
    if (loop) {
        g_main_loop_unref(loop);
        loop = NULL;
    }
    
    if (ctx.parser) {
        gst_h264_nal_parser_free(ctx.parser);
        ctx.parser = NULL;
    }
        

    if (ctx.det_map) {
        g_hash_table_destroy(ctx.det_map);
        ctx.det_map = NULL;
    }

    return ret;
}
