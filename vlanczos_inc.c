/*
 * Pure-C Vulkan Compute block-Lanczos backend for lanczos.c (Linux, VBITS=128).
 * This is not a separate compilation unit.  It loads libvulkan.so.1 at runtime
 * via dlopen/dlsym with zero Vulkan SDK headers or -lvulkan linker flags,
 * uses precompiled SPIR-V compute shaders from vlanczos_spv.inc.h, and falls
 * back silently to the CPU solver if no Vulkan GPU is available or any GPU
 * operation fails.
 *
 * Copyright (c) 2026 Dana Jacobsen.  See LICENSE for redistribution terms.
 */

#if NLA_USE_VULKAN

#include <dlfcn.h>

#include "vlanczos_spv.inc.h"

#define NLA_VK_MAX_STRIPES 64U
#ifndef NLA_VK_CSR_COLS
#define NLA_VK_CSR_COLS    0U
#endif
#ifndef NLA_VK_CSR_ROW_CHUNK
#define NLA_VK_CSR_ROW_CHUNK (1024U * 1024U)
#endif
#ifndef NLA_VK_CSC_ROWS
#define NLA_VK_CSC_ROWS    0U
#endif
#ifndef NLA_VK_CSC_SPLIT_U16
#define NLA_VK_CSC_SPLIT_U16 (-1)
#endif
#ifndef NLA_VK_FLAT_PACKED
#define NLA_VK_FLAT_PACKED (-1)
#endif
#ifndef NLA_VK_WARP_ITEMS
#define NLA_VK_WARP_ITEMS  256U
#endif
#if (NLA_VK_WARP_ITEMS < 32U) || (NLA_VK_WARP_ITEMS > 0x00ffffffU) || \
    ((NLA_VK_WARP_ITEMS & 31U) != 0U)
#error "NLA_VK_WARP_ITEMS must be a multiple of 32 in [32, 0x00ffffff]"
#endif
#ifndef NLA_VK_WAVE32
#define NLA_VK_WAVE32      1
#endif
#define NLA_VK_VENDOR_NVIDIA 0x10deU
#define NLA_VK_MAX_BIND    8U

/* Minimal Khronos Vulkan 1.1-1.3 C ABI declarations (64-bit LP64). */
typedef void *nla_vk_inst_t;
typedef void *nla_vk_pdev_t;
typedef void *nla_vk_dev_t;
typedef void *nla_vk_queue_t;
typedef void *nla_vk_cb_t;
typedef uint64_t nla_vk_handle_t;

#define NLA_VK_NULL       UINT64_C(0)
#define NLA_VK_WHOLE_SIZE UINT64_MAX
#define NLA_VK_API_1_1    ((1U << 22) | (1U << 12))
#define NLA_VK_API_1_3    ((1U << 22) | (3U << 12))

#define NLA_VK_STYPE_APP_INFO             0U
#define NLA_VK_STYPE_INST_CI              1U
#define NLA_VK_STYPE_DEV_QUEUE_CI         2U
#define NLA_VK_STYPE_DEV_CI               3U
#define NLA_VK_STYPE_SUBMIT_INFO          4U
#define NLA_VK_STYPE_MEM_ALLOC            5U
#define NLA_VK_STYPE_FENCE_CI             8U
#define NLA_VK_STYPE_BUF_CI              12U
#define NLA_VK_STYPE_SHADER_CI           16U
#define NLA_VK_STYPE_STAGE_CI            18U
#define NLA_VK_STYPE_COMP_PIPE_CI        29U
#define NLA_VK_STYPE_PIPE_LAYOUT_CI      30U
#define NLA_VK_STYPE_DSL_CI              32U
#define NLA_VK_STYPE_DPOOL_CI            33U
#define NLA_VK_STYPE_DS_ALLOC            34U
#define NLA_VK_STYPE_WRITE_DS            35U
#define NLA_VK_STYPE_CPOOL_CI            39U
#define NLA_VK_STYPE_CB_ALLOC            40U
#define NLA_VK_STYPE_CB_BEGIN            42U
#define NLA_VK_STYPE_MEM_BARRIER         46U
#define NLA_VK_STYPE_PDEV_PROPS2         1000059001U
#define NLA_VK_STYPE_SUBGROUP_PROPS      1000094000U
#define NLA_VK_STYPE_SG_CTRL_PROPS       1000225000U
#define NLA_VK_STYPE_REQ_SG_SIZE         1000225001U
#define NLA_VK_STYPE_SG_CTRL_FEATS       1000225002U

#define NLA_VK_DEV_INTEGRATED            1U
#define NLA_VK_DEV_DISCRETE              2U
#define NLA_VK_DEV_VIRTUAL               3U
#define NLA_VK_DEV_CPU                   4U

#define NLA_VK_QUEUE_COMPUTE_BIT         0x00000002U
#define NLA_VK_MEM_DEVICE_LOCAL          0x00000001U
#define NLA_VK_MEM_HOST_VISIBLE          0x00000002U
#define NLA_VK_MEM_HOST_COHERENT         0x00000004U
#define NLA_VK_MEM_HOST_CACHED           0x00000008U

#define NLA_VK_BUF_TRANSFER_SRC          0x00000001U
#define NLA_VK_BUF_TRANSFER_DST          0x00000002U
#define NLA_VK_BUF_STORAGE               0x00000020U
#define NLA_VK_DESC_STORAGE_BUF          7U
#define NLA_VK_STAGE_COMPUTE             0x00000020U
#define NLA_VK_SUBGROUP_SHUFFLE_BIT      0x00000010U
#define NLA_VK_BIND_COMPUTE              1U
#define NLA_VK_CPOOL_RESET_BIT           0x00000002U
#define NLA_VK_CB_ONE_TIME_BIT           0x00000001U

#define NLA_VK_PS_COMPUTE                0x00000800U
#define NLA_VK_PS_TRANSFER               0x00001000U
#define NLA_VK_PS_HOST                   0x00004000U
#define NLA_VK_ACC_SHADER_R              0x00000020U
#define NLA_VK_ACC_SHADER_W              0x00000040U
#define NLA_VK_ACC_XFER_R                0x00000800U
#define NLA_VK_ACC_XFER_W                0x00001000U
#define NLA_VK_ACC_HOST_R                0x00002000U
#define NLA_VK_ACC_HOST_W                0x00004000U

typedef struct {
  uint32_t sType;
  const void *pNext;
  const char *pApplicationName;
  uint32_t applicationVersion;
  const char *pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
} nla_vk_app_info_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  const nla_vk_app_info_t *pApplicationInfo;
  uint32_t enabledLayerCount;
  const char * const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char * const *ppEnabledExtensionNames;
} nla_vk_inst_ci_t;

typedef struct {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  uint32_t deviceType;
  char deviceName[256];
  uint8_t pipelineCacheUUID[16];
  uint64_t pad_limits[160];
} nla_vk_pdev_props_t;

typedef struct {
  uint32_t sType;
  void *pNext;
  nla_vk_pdev_props_t properties;
} nla_vk_pdev_props2_t;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t subgroupSize;
  uint32_t supportedStages;
  uint32_t supportedOperations;
  uint32_t quadOperationsInAllStages;
} nla_vk_sg_props_t;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t minSubgroupSize;
  uint32_t maxSubgroupSize;
  uint32_t maxComputeWorkgroupSubgroups;
  uint32_t requiredSubgroupSizeStages;
} nla_vk_sg_ctrl_props_t;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t subgroupSizeControl;
  uint32_t computeFullSubgroups;
} nla_vk_sg_ctrl_feats_t;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t requiredSubgroupSize;
} nla_vk_req_sg_size_t;

typedef struct {
  uint32_t propertyFlags;
  uint32_t heapIndex;
} nla_vk_mem_type_t;

typedef struct {
  uint64_t size;
  uint32_t flags;
} nla_vk_mem_heap_t;

typedef struct {
  uint32_t memoryTypeCount;
  nla_vk_mem_type_t memoryTypes[32];
  uint32_t memoryHeapCount;
  nla_vk_mem_heap_t memoryHeaps[16];
} nla_vk_mem_props_t;

typedef struct {
  uint32_t queueFlags;
  uint32_t queueCount;
  uint32_t timestampValidBits;
  uint32_t minImageTransferGranularity[3];
} nla_vk_qfam_props_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t queueFamilyIndex;
  uint32_t queueCount;
  const float *pQueuePriorities;
} nla_vk_dev_q_ci_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t queueCreateInfoCount;
  const nla_vk_dev_q_ci_t *pQueueCreateInfos;
  uint32_t enabledLayerCount;
  const char * const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char * const *ppEnabledExtensionNames;
  const void *pEnabledFeatures;
} nla_vk_dev_ci_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint64_t size;
  uint32_t usage;
  uint32_t sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
} nla_vk_buf_ci_t;

typedef struct {
  uint64_t size;
  uint64_t alignment;
  uint32_t memoryTypeBits;
} nla_vk_mem_req_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint64_t allocationSize;
  uint32_t memoryTypeIndex;
} nla_vk_mem_alloc_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  size_t codeSize;
  const uint32_t *pCode;
} nla_vk_shader_ci_t;

typedef struct {
  uint32_t binding;
  uint32_t descriptorType;
  uint32_t descriptorCount;
  uint32_t stageFlags;
  const void *pImmutableSamplers;
} nla_vk_dsl_bind_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t bindingCount;
  const nla_vk_dsl_bind_t *pBindings;
} nla_vk_dsl_ci_t;

typedef struct {
  uint32_t stageFlags;
  uint32_t offset;
  uint32_t size;
} nla_vk_push_range_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t setLayoutCount;
  const nla_vk_handle_t *pSetLayouts;
  uint32_t pushConstantRangeCount;
  const nla_vk_push_range_t *pPushConstantRanges;
} nla_vk_pl_ci_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t stage;
  nla_vk_handle_t module;
  const char *pName;
  const void *pSpecializationInfo;
} nla_vk_stage_ci_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  nla_vk_stage_ci_t stage;
  nla_vk_handle_t layout;
  nla_vk_handle_t basePipelineHandle;
  int32_t basePipelineIndex;
} nla_vk_cp_ci_t;

typedef struct {
  uint32_t type;
  uint32_t descriptorCount;
} nla_vk_dp_size_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t maxSets;
  uint32_t poolSizeCount;
  const nla_vk_dp_size_t *pPoolSizes;
} nla_vk_dpool_ci_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  nla_vk_handle_t descriptorPool;
  uint32_t descriptorSetCount;
  const nla_vk_handle_t *pSetLayouts;
} nla_vk_ds_alloc_t;

typedef struct {
  nla_vk_handle_t buffer;
  uint64_t offset;
  uint64_t range;
} nla_vk_dbuf_info_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  nla_vk_handle_t dstSet;
  uint32_t dstBinding;
  uint32_t dstArrayElement;
  uint32_t descriptorCount;
  uint32_t descriptorType;
  const void *pImageInfo;
  const nla_vk_dbuf_info_t *pBufferInfo;
  const nla_vk_handle_t *pTexelBufferView;
} nla_vk_write_ds_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  uint32_t queueFamilyIndex;
} nla_vk_cpool_ci_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  nla_vk_handle_t commandPool;
  uint32_t level;
  uint32_t commandBufferCount;
} nla_vk_cb_alloc_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
  const void *pInheritanceInfo;
} nla_vk_cb_begin_t;

typedef struct {
  uint64_t srcOffset;
  uint64_t dstOffset;
  uint64_t size;
} nla_vk_buf_copy_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t srcAccessMask;
  uint32_t dstAccessMask;
} nla_vk_mem_barrier_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t waitSemaphoreCount;
  const nla_vk_handle_t *pWaitSemaphores;
  const uint32_t *pWaitDstStageMask;
  uint32_t commandBufferCount;
  const nla_vk_cb_t *pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const nla_vk_handle_t *pSignalSemaphores;
} nla_vk_submit_t;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t flags;
} nla_vk_fence_ci_t;

typedef struct {
  void *(*getInstProcAddr)(nla_vk_inst_t, const char *);
  void *(*getDevProcAddr)(nla_vk_dev_t, const char *);
  int32_t (*createInstance)(const nla_vk_inst_ci_t *, const void *, nla_vk_inst_t *);
  void (*destroyInstance)(nla_vk_inst_t, const void *);
  int32_t (*enumPhysDevs)(nla_vk_inst_t, uint32_t *, nla_vk_pdev_t *);
  void (*getPdevProps)(nla_vk_pdev_t, nla_vk_pdev_props_t *);
  void (*getPdevProps2)(nla_vk_pdev_t, nla_vk_pdev_props2_t *);
  void (*getPdevMemProps)(nla_vk_pdev_t, nla_vk_mem_props_t *);
  void (*getPdevQFamProps)(nla_vk_pdev_t, uint32_t *, nla_vk_qfam_props_t *);
  int32_t (*createDevice)(nla_vk_pdev_t, const nla_vk_dev_ci_t *, const void *, nla_vk_dev_t *);
  void (*destroyDevice)(nla_vk_dev_t, const void *);
  void (*getDevQueue)(nla_vk_dev_t, uint32_t, uint32_t, nla_vk_queue_t *);
  int32_t (*createBuffer)(nla_vk_dev_t, const nla_vk_buf_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyBuffer)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  void (*getBufMemReq)(nla_vk_dev_t, nla_vk_handle_t, nla_vk_mem_req_t *);
  int32_t (*allocMem)(nla_vk_dev_t, const nla_vk_mem_alloc_t *, const void *, nla_vk_handle_t *);
  void (*freeMem)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*bindBufMem)(nla_vk_dev_t, nla_vk_handle_t, nla_vk_handle_t, uint64_t);
  int32_t (*mapMem)(nla_vk_dev_t, nla_vk_handle_t, uint64_t, uint64_t, uint32_t, void **);
  void (*unmapMem)(nla_vk_dev_t, nla_vk_handle_t);
  int32_t (*createShader)(nla_vk_dev_t, const nla_vk_shader_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyShader)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*createDSL)(nla_vk_dev_t, const nla_vk_dsl_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyDSL)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*createPipeLayout)(nla_vk_dev_t, const nla_vk_pl_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyPipeLayout)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*createCompPipes)(nla_vk_dev_t, nla_vk_handle_t, uint32_t, const nla_vk_cp_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyPipe)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*createDPool)(nla_vk_dev_t, const nla_vk_dpool_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyDPool)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*allocDS)(nla_vk_dev_t, const nla_vk_ds_alloc_t *, nla_vk_handle_t *);
  void (*updateDS)(nla_vk_dev_t, uint32_t, const nla_vk_write_ds_t *, uint32_t, const void *);
  int32_t (*createCPool)(nla_vk_dev_t, const nla_vk_cpool_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyCPool)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*allocCB)(nla_vk_dev_t, const nla_vk_cb_alloc_t *, nla_vk_cb_t *);
  void (*freeCB)(nla_vk_dev_t, nla_vk_handle_t, uint32_t, const nla_vk_cb_t *);
  int32_t (*beginCB)(nla_vk_cb_t, const nla_vk_cb_begin_t *);
  int32_t (*endCB)(nla_vk_cb_t);
  void (*cmdBindPipe)(nla_vk_cb_t, uint32_t, nla_vk_handle_t);
  void (*cmdBindDS)(nla_vk_cb_t, uint32_t, nla_vk_handle_t, uint32_t, uint32_t, const nla_vk_handle_t *, uint32_t, const uint32_t *);
  void (*cmdPushConst)(nla_vk_cb_t, nla_vk_handle_t, uint32_t, uint32_t, uint32_t, const void *);
  void (*cmdDispatch)(nla_vk_cb_t, uint32_t, uint32_t, uint32_t);
  void (*cmdCopyBuf)(nla_vk_cb_t, nla_vk_handle_t, nla_vk_handle_t, uint32_t, const nla_vk_buf_copy_t *);
  void (*cmdFillBuf)(nla_vk_cb_t, nla_vk_handle_t, uint64_t, uint64_t, uint32_t);
  void (*cmdBarrier)(nla_vk_cb_t, uint32_t, uint32_t, uint32_t, uint32_t, const nla_vk_mem_barrier_t *, uint32_t, const void *, uint32_t, const void *);
  int32_t (*createFence)(nla_vk_dev_t, const nla_vk_fence_ci_t *, const void *, nla_vk_handle_t *);
  void (*destroyFence)(nla_vk_dev_t, nla_vk_handle_t, const void *);
  int32_t (*resetFences)(nla_vk_dev_t, uint32_t, const nla_vk_handle_t *);
  int32_t (*waitFences)(nla_vk_dev_t, uint32_t, const nla_vk_handle_t *, uint32_t, uint64_t);
  int32_t (*queueSubmit)(nla_vk_queue_t, uint32_t, const nla_vk_submit_t *, nla_vk_handle_t);
  int32_t (*devWaitIdle)(nla_vk_dev_t);
} nla_vk_fn_t;

typedef struct {
  nla_vk_handle_t buf;
  nla_vk_handle_t mem;
  uint64_t size;
  void *mapped;
} nla_vk_buf_t;

typedef struct { uint32_t ncols, dense_slabs, num_groups, pad; } nla_v_dense_p_t;
typedef struct { uint32_t row_begin, row_count, add_mode, pad; } nla_v_band_p_t;
typedef struct { uint32_t ncols, dense_slabs, add_mode, has_u16; } nla_v_csc_p_t;
typedef struct { uint32_t ncols, num_groups, out_base, pad; } nla_v_inner_p_t;
typedef struct { uint32_t total_nnz, num_warps, warp_items, pad; } nla_v_flat_p_t;
typedef struct {
  uint32_t mask0[4];
  uint32_t ncols, use_f, p0, p1;
  nla_vec_t tbl_D[512], tbl_E[512], tbl_F[512], tbl_DX[512];
} nla_v_update_p_t;

typedef struct {
  nla_vk_fn_t fn;
  nla_vk_inst_t inst;
  nla_vk_pdev_t pdev;
  nla_vk_dev_t dev;
  nla_vk_queue_t queue;
  uint32_t qfam;
  uint32_t vendor_id;
  int use_wave32;
  uint32_t subgroup_size;
  int use_flat_packed;
  nla_vk_mem_props_t mem_props;
  nla_vk_handle_t dsl;
  nla_vk_handle_t pl;
  nla_vk_handle_t cpool;
  nla_vk_handle_t fence;

  nla_vk_handle_t p_dense_partial;
  nla_vk_handle_t p_dense_reduce;
  nla_vk_handle_t p_csr_tg;
  nla_vk_handle_t p_csr_s32;
  nla_vk_handle_t p_csr_s16;
  nla_vk_handle_t p_csr_s8;
  nla_vk_handle_t p_csc_s16;
  nla_vk_handle_t p_dense_extra;
  nla_vk_handle_t p_inner_both_p;
  nla_vk_handle_t p_inner_both_r;
  nla_vk_handle_t p_inner_s_p;
  nla_vk_handle_t p_inner_s_r;
  nla_vk_handle_t p_vec_update;
  nla_vk_handle_t p_ss_u16;
  nla_vk_handle_t p_ss_packed;

  nla_vk_buf_t buf_csr_off[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csr_rids[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csr_cols[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csr_trows[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csc_u16_off;
  nla_vk_buf_t buf_csc_u16_rows;
  nla_vk_buf_t buf_csc_u16_trows;
  nla_vk_buf_t buf_csc_u32_off[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csc_u32_rids[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csc_u32_rows[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_csc_u32_trows[NLA_VK_MAX_STRIPES];
  nla_vk_buf_t buf_dense_bits;
  nla_vk_buf_t buf_dense_part;
  nla_vk_buf_t buf_dense_tbl;
  nla_vk_buf_t buf_w;
  nla_vk_buf_t buf_inner_p1;
  nla_vk_buf_t buf_inner_p2;
  nla_vk_buf_t buf_inner_p3;
  nla_vk_buf_t buf_inner_out;
  nla_vk_buf_t buf_update;

  uint32_t ncols, sparse_rows, dense_slabs;
  uint32_t dense_groups, inner_groups;
  uint32_t csr_nstripes, csc_nstripes;
  uint32_t stripe_band[NLA_VK_MAX_STRIPES][3];
  uint32_t csr_nnz[NLA_VK_MAX_STRIPES];
  uint32_t csr_xbase[NLA_VK_MAX_STRIPES];
  uint32_t csr_bits[NLA_VK_MAX_STRIPES];
  uint32_t csc_u16_nnz;
  uint32_t csc_u32_nnz[NLA_VK_MAX_STRIPES];
  uint32_t csc_u32_xbase[NLA_VK_MAX_STRIPES];
  uint32_t csc_u32_bits[NLA_VK_MAX_STRIPES];
  int use_u16_csc;
} nla_vk_ctx_t;

static int nla_vk_load_inst(const nla_vk_fn_t *fn, nla_vk_inst_t inst,
                            const char *name, void *dst) {
  void *sym = fn->getInstProcAddr(inst, name);
  if (sym == NULL)
    return 0;
  memcpy(dst, &sym, sizeof(sym));
  return 1;
}

static int nla_vk_load_dev(const nla_vk_fn_t *fn, nla_vk_dev_t dev,
                           const char *name, void *dst) {
  void *sym = fn->getDevProcAddr(dev, name);
  if (sym == NULL)
    return 0;
  memcpy(dst, &sym, sizeof(sym));
  return 1;
}

static int nla_vk_find_mem(const nla_vk_ctx_t *ctx, uint32_t type_bits,
                           uint32_t req, uint32_t pref) {
  uint32_t i;
  for (i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
    uint32_t fl = ctx->mem_props.memoryTypes[i].propertyFlags;
    if ((type_bits & (1U << i)) != 0U && (fl & (req | pref)) == (req | pref))
      return (int)i;
  }
  for (i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
    uint32_t fl = ctx->mem_props.memoryTypes[i].propertyFlags;
    if ((type_bits & (1U << i)) != 0U && (fl & req) == req)
      return (int)i;
  }
  return -1;
}

static void nla_vk_buf_destroy(const nla_vk_ctx_t *ctx, nla_vk_buf_t *b) {
  if (b->mapped != NULL) {
    ctx->fn.unmapMem(ctx->dev, b->mem);
    b->mapped = NULL;
  }
  if (b->buf != NLA_VK_NULL) {
    ctx->fn.destroyBuffer(ctx->dev, b->buf, NULL);
    b->buf = NLA_VK_NULL;
  }
  if (b->mem != NLA_VK_NULL) {
    ctx->fn.freeMem(ctx->dev, b->mem, NULL);
    b->mem = NLA_VK_NULL;
  }
  b->size = 0;
}

static int nla_vk_buf_create(const nla_vk_ctx_t *ctx, uint64_t bytes,
                             uint32_t usage, uint32_t req_mem,
                             uint32_t pref_mem, int map_it,
                             nla_vk_buf_t *out) {
  nla_vk_buf_ci_t bci;
  nla_vk_mem_req_t mr;
  nla_vk_mem_alloc_t mai;
  int mt;
  uint64_t alloc_bytes = bytes != 0 ? ((bytes + 3U) & ~UINT64_C(3)) : UINT64_C(16);

  memset(out, 0, sizeof(*out));
  memset(&bci, 0, sizeof(bci));
  bci.sType = NLA_VK_STYPE_BUF_CI;
  bci.size = alloc_bytes;
  bci.usage = usage;
  bci.sharingMode = 0U;
  if (ctx->fn.createBuffer(ctx->dev, &bci, NULL, &out->buf) != 0)
    return 0;
  ctx->fn.getBufMemReq(ctx->dev, out->buf, &mr);
  mt = nla_vk_find_mem(ctx, mr.memoryTypeBits, req_mem, pref_mem);
  if (mt < 0) {
    nla_vk_buf_destroy(ctx, out);
    return 0;
  }
  memset(&mai, 0, sizeof(mai));
  mai.sType = NLA_VK_STYPE_MEM_ALLOC;
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = (uint32_t)mt;
  if (ctx->fn.allocMem(ctx->dev, &mai, NULL, &out->mem) != 0 ||
      ctx->fn.bindBufMem(ctx->dev, out->buf, out->mem, 0) != 0) {
    nla_vk_buf_destroy(ctx, out);
    return 0;
  }
  out->size = alloc_bytes;
  if (map_it) {
    if (ctx->fn.mapMem(ctx->dev, out->mem, 0, NLA_VK_WHOLE_SIZE, 0U,
                       &out->mapped) != 0) {
      nla_vk_buf_destroy(ctx, out);
      return 0;
    }
  }
  return 1;
}

static int nla_vk_submit_wait(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb) {
  nla_vk_submit_t si;
  memset(&si, 0, sizeof(si));
  si.sType = NLA_VK_STYPE_SUBMIT_INFO;
  si.commandBufferCount = 1U;
  si.pCommandBuffers = &cb;
  if (ctx->fn.resetFences(ctx->dev, 1U, &ctx->fence) != 0)
    return 0;
  if (ctx->fn.queueSubmit(ctx->queue, 1U, &si, ctx->fence) != 0)
    return 0;
  return ctx->fn.waitFences(ctx->dev, 1U, &ctx->fence, 1U, UINT64_MAX) == 0;
}

static int nla_vk_oneshot_begin(const nla_vk_ctx_t *ctx, nla_vk_cb_t *cb_out) {
  nla_vk_cb_alloc_t ca;
  nla_vk_cb_begin_t bi;
  memset(&ca, 0, sizeof(ca));
  ca.sType = NLA_VK_STYPE_CB_ALLOC;
  ca.commandPool = ctx->cpool;
  ca.level = 0U;
  ca.commandBufferCount = 1U;
  if (ctx->fn.allocCB(ctx->dev, &ca, cb_out) != 0)
    return 0;
  memset(&bi, 0, sizeof(bi));
  bi.sType = NLA_VK_STYPE_CB_BEGIN;
  bi.flags = NLA_VK_CB_ONE_TIME_BIT;
  if (ctx->fn.beginCB(*cb_out, &bi) != 0) {
    ctx->fn.freeCB(ctx->dev, ctx->cpool, 1U, cb_out);
    *cb_out = NULL;
    return 0;
  }
  return 1;
}

static int nla_vk_oneshot_end(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb) {
  int ok = (ctx->fn.endCB(cb) == 0) && nla_vk_submit_wait(ctx, cb);
  ctx->fn.freeCB(ctx->dev, ctx->cpool, 1U, &cb);
  return ok;
}

static int nla_vk_upload(const nla_vk_ctx_t *ctx, const void *data,
                         size_t bytes, nla_vk_buf_t *dst) {
  uint32_t usage = NLA_VK_BUF_STORAGE | NLA_VK_BUF_TRANSFER_DST |
                   NLA_VK_BUF_TRANSFER_SRC;
  if (!nla_vk_buf_create(ctx, (uint64_t)bytes, usage,
                         NLA_VK_MEM_DEVICE_LOCAL, 0U, 0, dst))
    return 0;
  if (data != NULL && bytes != 0) {
    nla_vk_buf_t stage;
    nla_vk_cb_t cb = NULL;
    nla_vk_buf_copy_t cp;
    int ok;
    if (!nla_vk_buf_create(ctx, (uint64_t)bytes, NLA_VK_BUF_TRANSFER_SRC,
                           NLA_VK_MEM_HOST_VISIBLE | NLA_VK_MEM_HOST_COHERENT,
                           0U, 1, &stage)) {
      nla_vk_buf_destroy(ctx, dst);
      return 0;
    }
    memcpy(stage.mapped, data, bytes);
    ok = nla_vk_oneshot_begin(ctx, &cb);
    if (ok) {
      cp.srcOffset = 0;
      cp.dstOffset = 0;
      cp.size = (uint64_t)bytes;
      ctx->fn.cmdCopyBuf(cb, stage.buf, dst->buf, 1U, &cp);
      ok = nla_vk_oneshot_end(ctx, cb);
    }
    nla_vk_buf_destroy(ctx, &stage);
    if (!ok) {
      nla_vk_buf_destroy(ctx, dst);
      return 0;
    }
  }
  return 1;
}

static int nla_vk_zero(const nla_vk_ctx_t *ctx, const nla_vk_buf_t *buf) {
  nla_vk_cb_t cb = NULL;
  if (!nla_vk_oneshot_begin(ctx, &cb))
    return 0;
  ctx->fn.cmdFillBuf(cb, buf->buf, 0, buf->size, 0U);
  return nla_vk_oneshot_end(ctx, cb);
}

static int nla_vk_download(const nla_vk_ctx_t *ctx, const nla_vk_buf_t *src,
                           void *dst, size_t bytes) {
  nla_vk_buf_t stage;
  nla_vk_cb_t cb = NULL;
  nla_vk_buf_copy_t cp;
  nla_vk_mem_barrier_t mb;
  int ok;
  if (!nla_vk_buf_create(ctx, (uint64_t)bytes, NLA_VK_BUF_TRANSFER_DST,
                         NLA_VK_MEM_HOST_VISIBLE | NLA_VK_MEM_HOST_COHERENT,
                         NLA_VK_MEM_HOST_CACHED, 1, &stage))
    return 0;
  ok = nla_vk_oneshot_begin(ctx, &cb);
  if (ok) {
    cp.srcOffset = 0;
    cp.dstOffset = 0;
    cp.size = (uint64_t)bytes;
    ctx->fn.cmdCopyBuf(cb, src->buf, stage.buf, 1U, &cp);
    mb.sType = NLA_VK_STYPE_MEM_BARRIER;
    mb.pNext = NULL;
    mb.srcAccessMask = NLA_VK_ACC_XFER_W;
    mb.dstAccessMask = NLA_VK_ACC_HOST_R;
    ctx->fn.cmdBarrier(cb, NLA_VK_PS_TRANSFER, NLA_VK_PS_HOST, 0U,
                       1U, &mb, 0U, NULL, 0U, NULL);
    ok = nla_vk_oneshot_end(ctx, cb);
    if (ok)
      memcpy(dst, stage.mapped, bytes);
  }
  nla_vk_buf_destroy(ctx, &stage);
  return ok;
}

static nla_vk_handle_t nla_vk_make_pipe(const nla_vk_ctx_t *ctx,
                                        const uint32_t *code, size_t code_bytes,
                                        int want_wave32) {
  nla_vk_shader_ci_t sci;
  nla_vk_cp_ci_t pci;
  nla_vk_req_sg_size_t rsg;
  nla_vk_handle_t mod = NLA_VK_NULL, pipe = NLA_VK_NULL;

  memset(&sci, 0, sizeof(sci));
  sci.sType = NLA_VK_STYPE_SHADER_CI;
  sci.codeSize = code_bytes;
  sci.pCode = code;
  if (ctx->fn.createShader(ctx->dev, &sci, NULL, &mod) != 0)
    return NLA_VK_NULL;

  memset(&pci, 0, sizeof(pci));
  pci.sType = NLA_VK_STYPE_COMP_PIPE_CI;
  pci.stage.sType = NLA_VK_STYPE_STAGE_CI;
  pci.stage.stage = NLA_VK_STAGE_COMPUTE;
  pci.stage.module = mod;
  pci.stage.pName = "main";
  if (want_wave32 && ctx->use_wave32) {
    memset(&rsg, 0, sizeof(rsg));
    rsg.sType = NLA_VK_STYPE_REQ_SG_SIZE;
    rsg.requiredSubgroupSize = 32U;
    pci.stage.pNext = &rsg;
  }
  pci.layout = ctx->pl;
  pci.basePipelineIndex = -1;
  if (ctx->fn.createCompPipes(ctx->dev, NLA_VK_NULL, 1U, &pci, NULL, &pipe) != 0)
    pipe = NLA_VK_NULL;
  ctx->fn.destroyShader(ctx->dev, mod, NULL);
  return pipe;
}

static void nla_vk_ctx_destroy(nla_vk_ctx_t *ctx) {
  uint32_t s;
  if (ctx->dev != NULL) {
    if (ctx->fn.devWaitIdle)
      ctx->fn.devWaitIdle(ctx->dev);
    for (s = 0; s < NLA_VK_MAX_STRIPES; s++) {
      nla_vk_buf_destroy(ctx, &ctx->buf_csr_off[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csr_rids[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csr_cols[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csr_trows[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csc_u32_off[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csc_u32_rids[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csc_u32_rows[s]);
      nla_vk_buf_destroy(ctx, &ctx->buf_csc_u32_trows[s]);
    }
    nla_vk_buf_destroy(ctx, &ctx->buf_csc_u16_off);
    nla_vk_buf_destroy(ctx, &ctx->buf_csc_u16_rows);
    nla_vk_buf_destroy(ctx, &ctx->buf_csc_u16_trows);
    nla_vk_buf_destroy(ctx, &ctx->buf_dense_bits);
    nla_vk_buf_destroy(ctx, &ctx->buf_dense_part);
    nla_vk_buf_destroy(ctx, &ctx->buf_dense_tbl);
    nla_vk_buf_destroy(ctx, &ctx->buf_w);
    nla_vk_buf_destroy(ctx, &ctx->buf_inner_p1);
    nla_vk_buf_destroy(ctx, &ctx->buf_inner_p2);
    nla_vk_buf_destroy(ctx, &ctx->buf_inner_p3);
    nla_vk_buf_destroy(ctx, &ctx->buf_inner_out);
    nla_vk_buf_destroy(ctx, &ctx->buf_update);

    if (ctx->p_dense_partial) ctx->fn.destroyPipe(ctx->dev, ctx->p_dense_partial, NULL);
    if (ctx->p_dense_reduce)  ctx->fn.destroyPipe(ctx->dev, ctx->p_dense_reduce, NULL);
    if (ctx->p_csr_tg)        ctx->fn.destroyPipe(ctx->dev, ctx->p_csr_tg, NULL);
    if (ctx->p_csr_s32)       ctx->fn.destroyPipe(ctx->dev, ctx->p_csr_s32, NULL);
    if (ctx->p_csr_s16)       ctx->fn.destroyPipe(ctx->dev, ctx->p_csr_s16, NULL);
    if (ctx->p_csr_s8)        ctx->fn.destroyPipe(ctx->dev, ctx->p_csr_s8, NULL);
    if (ctx->p_csc_s16)       ctx->fn.destroyPipe(ctx->dev, ctx->p_csc_s16, NULL);
    if (ctx->p_dense_extra)   ctx->fn.destroyPipe(ctx->dev, ctx->p_dense_extra, NULL);
    if (ctx->p_inner_both_p)  ctx->fn.destroyPipe(ctx->dev, ctx->p_inner_both_p, NULL);
    if (ctx->p_inner_both_r)  ctx->fn.destroyPipe(ctx->dev, ctx->p_inner_both_r, NULL);
    if (ctx->p_inner_s_p)     ctx->fn.destroyPipe(ctx->dev, ctx->p_inner_s_p, NULL);
    if (ctx->p_inner_s_r)     ctx->fn.destroyPipe(ctx->dev, ctx->p_inner_s_r, NULL);
    if (ctx->p_vec_update)    ctx->fn.destroyPipe(ctx->dev, ctx->p_vec_update, NULL);
    if (ctx->p_ss_u16)        ctx->fn.destroyPipe(ctx->dev, ctx->p_ss_u16, NULL);
    if (ctx->p_ss_packed)     ctx->fn.destroyPipe(ctx->dev, ctx->p_ss_packed, NULL);
    if (ctx->fence)           ctx->fn.destroyFence(ctx->dev, ctx->fence, NULL);
    if (ctx->cpool)           ctx->fn.destroyCPool(ctx->dev, ctx->cpool, NULL);
    if (ctx->pl)              ctx->fn.destroyPipeLayout(ctx->dev, ctx->pl, NULL);
    if (ctx->dsl)             ctx->fn.destroyDSL(ctx->dev, ctx->dsl, NULL);
    if (ctx->fn.destroyDevice)
      ctx->fn.destroyDevice(ctx->dev, NULL);
    ctx->dev = NULL;
  }
  if (ctx->inst != NULL) {
    if (ctx->fn.destroyInstance)
      ctx->fn.destroyInstance(ctx->inst, NULL);
    ctx->inst = NULL;
  }
}

static int nla_vk_init_device(nla_vk_ctx_t *ctx, int verbose) {
  nla_vk_app_info_t app;
  nla_vk_inst_ci_t ici;
  nla_vk_pdev_t pdevs[16];
  uint32_t ndevs = 16U, i, best_score = 0U, best_qfam = 0U;
  nla_vk_pdev_t best_pdev = NULL;
  nla_vk_pdev_props_t best_props;
  uint32_t best_sg = 0U;
  int best_w32 = 0;
  float prio = 1.0f;
  nla_vk_dev_q_ci_t qci;
  nla_vk_dev_ci_t dci;
  nla_vk_sg_ctrl_feats_t sgf;
  nla_vk_dsl_bind_t binds[NLA_VK_MAX_BIND];
  nla_vk_dsl_ci_t dslci;
  nla_vk_push_range_t pr;
  nla_vk_pl_ci_t plci;
  nla_vk_cpool_ci_t cpci;
  nla_vk_fence_ci_t fci;
  void *dl, *sym;

  memset(ctx, 0, sizeof(*ctx));
  memset(&best_props, 0, sizeof(best_props));
  dl = dlopen("libvulkan.so.1", RTLD_LAZY);
  if (dl == NULL)
    dl = dlopen("libvulkan.so", RTLD_LAZY);
  if (dl == NULL)
    return 0;
  sym = dlsym(dl, "vkGetInstanceProcAddr");
  if (sym == NULL) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }
  memcpy(&ctx->fn.getInstProcAddr, &sym, sizeof(sym));
  if (!nla_vk_load_inst(&ctx->fn, NULL, "vkCreateInstance", &ctx->fn.createInstance)) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  memset(&app, 0, sizeof(app));
  app.sType = NLA_VK_STYPE_APP_INFO;
  app.pApplicationName = "msiqs";
  app.apiVersion = NLA_VK_API_1_3;
  memset(&ici, 0, sizeof(ici));
  ici.sType = NLA_VK_STYPE_INST_CI;
  ici.pApplicationInfo = &app;
  if (ctx->fn.createInstance(&ici, NULL, &ctx->inst) != 0) {
    app.apiVersion = NLA_VK_API_1_1;
    if (ctx->fn.createInstance(&ici, NULL, &ctx->inst) != 0) {
      nla_vk_ctx_destroy(ctx);
      return 0;
    }
  }

  if (!nla_vk_load_inst(&ctx->fn, ctx->inst, "vkDestroyInstance", &ctx->fn.destroyInstance) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkEnumeratePhysicalDevices", &ctx->fn.enumPhysDevs) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkGetPhysicalDeviceProperties", &ctx->fn.getPdevProps) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkGetPhysicalDeviceProperties2", &ctx->fn.getPdevProps2) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkGetPhysicalDeviceMemoryProperties", &ctx->fn.getPdevMemProps) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkGetPhysicalDeviceQueueFamilyProperties", &ctx->fn.getPdevQFamProps) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkCreateDevice", &ctx->fn.createDevice) ||
      !nla_vk_load_inst(&ctx->fn, ctx->inst, "vkGetDeviceProcAddr", &ctx->fn.getDevProcAddr)) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  if (ctx->fn.enumPhysDevs(ctx->inst, &ndevs, pdevs) < 0 || ndevs == 0U) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  for (i = 0; i < ndevs; i++) {
    nla_vk_pdev_props2_t p2;
    nla_vk_sg_props_t sgp;
    nla_vk_sg_ctrl_props_t sgcp;
    nla_vk_qfam_props_t qf[16];
    uint32_t nqf = 16U, q, q_pick = UINT32_MAX, score;
    int can_w32 = 0;

    memset(&p2, 0, sizeof(p2));
    memset(&sgp, 0, sizeof(sgp));
    memset(&sgcp, 0, sizeof(sgcp));
    p2.sType = NLA_VK_STYPE_PDEV_PROPS2;
    sgp.sType = NLA_VK_STYPE_SUBGROUP_PROPS;
    sgcp.sType = NLA_VK_STYPE_SG_CTRL_PROPS;
    p2.pNext = &sgp;

    ctx->fn.getPdevProps(pdevs[i], &p2.properties);
    if (p2.properties.apiVersion < NLA_VK_API_1_1 ||
        p2.properties.deviceType == NLA_VK_DEV_CPU)
      continue;
    if (app.apiVersion >= NLA_VK_API_1_3 &&
        p2.properties.apiVersion >= NLA_VK_API_1_3)
      sgp.pNext = &sgcp;
    ctx->fn.getPdevProps2(pdevs[i], &p2);
    if ((sgp.supportedStages & NLA_VK_STAGE_COMPUTE) == 0U ||
        (sgp.supportedOperations & NLA_VK_SUBGROUP_SHUFFLE_BIT) == 0U)
      continue;
    if (NLA_VK_WAVE32 && app.apiVersion >= NLA_VK_API_1_3 &&
        p2.properties.apiVersion >= NLA_VK_API_1_3 &&
        (sgcp.requiredSubgroupSizeStages & NLA_VK_STAGE_COMPUTE) != 0U &&
        sgcp.maxComputeWorkgroupSubgroups >= 8U &&
        sgcp.minSubgroupSize <= 32U && sgcp.maxSubgroupSize >= 32U)
      can_w32 = 1;
    if (sgp.subgroupSize < 32U && !can_w32)
      continue;

    ctx->fn.getPdevQFamProps(pdevs[i], &nqf, qf);
    for (q = 0; q < nqf; q++) {
      if ((qf[q].queueFlags & NLA_VK_QUEUE_COMPUTE_BIT) != 0U && qf[q].queueCount > 0U) {
        if (q_pick == UINT32_MAX || (qf[q].queueFlags & 1U) == 0U)
          q_pick = q;
      }
    }
    if (q_pick == UINT32_MAX)
      continue;

    score = (p2.properties.deviceType == NLA_VK_DEV_DISCRETE) ? 3U :
            (p2.properties.deviceType == NLA_VK_DEV_INTEGRATED) ? 2U : 1U;
    if (score > best_score) {
      best_score = score;
      best_pdev = pdevs[i];
      best_props = p2.properties;
      best_qfam = q_pick;
      best_sg = sgp.subgroupSize;
      best_w32 = can_w32;
    }
  }

  if (best_pdev == NULL) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  ctx->pdev = best_pdev;
  ctx->qfam = best_qfam;
  ctx->vendor_id = best_props.vendorID;
  ctx->use_wave32 = best_w32;
  ctx->fn.getPdevMemProps(ctx->pdev, &ctx->mem_props);

  memset(&qci, 0, sizeof(qci));
  qci.sType = NLA_VK_STYPE_DEV_QUEUE_CI;
  qci.queueFamilyIndex = ctx->qfam;
  qci.queueCount = 1U;
  qci.pQueuePriorities = &prio;

  memset(&dci, 0, sizeof(dci));
  dci.sType = NLA_VK_STYPE_DEV_CI;
  dci.queueCreateInfoCount = 1U;
  dci.pQueueCreateInfos = &qci;
  if (ctx->use_wave32) {
    memset(&sgf, 0, sizeof(sgf));
    sgf.sType = NLA_VK_STYPE_SG_CTRL_FEATS;
    sgf.subgroupSizeControl = 1U;
    dci.pNext = &sgf;
  }
  if (ctx->fn.createDevice(ctx->pdev, &dci, NULL, &ctx->dev) != 0) {
    if (ctx->use_wave32 && best_sg >= 32U) {
      ctx->use_wave32 = 0;
      dci.pNext = NULL;
      if (ctx->fn.createDevice(ctx->pdev, &dci, NULL, &ctx->dev) != 0) {
        nla_vk_ctx_destroy(ctx);
        return 0;
      }
    } else {
      nla_vk_ctx_destroy(ctx);
      return 0;
    }
  }
  ctx->subgroup_size = ctx->use_wave32 ? 32U : best_sg;
  /* Flat bit-packed segmented-scan SpMV uses fire-and-forget L2 atomicXor
   * reductions (RED.E.XOR), which wins strongly on NVIDIA GPUs (+48% on RTX
   * PRO 6000) while AMD RDNA prefers the non-atomic banded/simd16 path.
   * Shaders assume fixed subgroup size 32, so require wave32 control unless
   * running on NVIDIA (where hardware warp size is always 32). */
  if (ctx->use_wave32 ||
      (ctx->vendor_id == NLA_VK_VENDOR_NVIDIA && ctx->subgroup_size == 32U)) {
    if (NLA_VK_FLAT_PACKED > 0)
      ctx->use_flat_packed = 1;
    else if (NLA_VK_FLAT_PACKED == 0)
      ctx->use_flat_packed = 0;
    else
      ctx->use_flat_packed = (ctx->vendor_id == NLA_VK_VENDOR_NVIDIA) ? 1 : 0;
  } else {
    ctx->use_flat_packed = 0;
  }

  if (!nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyDevice", &ctx->fn.destroyDevice) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkGetDeviceQueue", &ctx->fn.getDevQueue) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateBuffer", &ctx->fn.createBuffer) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyBuffer", &ctx->fn.destroyBuffer) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkGetBufferMemoryRequirements", &ctx->fn.getBufMemReq) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkAllocateMemory", &ctx->fn.allocMem) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkFreeMemory", &ctx->fn.freeMem) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkBindBufferMemory", &ctx->fn.bindBufMem) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkMapMemory", &ctx->fn.mapMem) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkUnmapMemory", &ctx->fn.unmapMem) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateShaderModule", &ctx->fn.createShader) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyShaderModule", &ctx->fn.destroyShader) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateDescriptorSetLayout", &ctx->fn.createDSL) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyDescriptorSetLayout", &ctx->fn.destroyDSL) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreatePipelineLayout", &ctx->fn.createPipeLayout) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyPipelineLayout", &ctx->fn.destroyPipeLayout) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateComputePipelines", &ctx->fn.createCompPipes) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyPipeline", &ctx->fn.destroyPipe) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateDescriptorPool", &ctx->fn.createDPool) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyDescriptorPool", &ctx->fn.destroyDPool) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkAllocateDescriptorSets", &ctx->fn.allocDS) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkUpdateDescriptorSets", &ctx->fn.updateDS) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateCommandPool", &ctx->fn.createCPool) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyCommandPool", &ctx->fn.destroyCPool) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkAllocateCommandBuffers", &ctx->fn.allocCB) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkFreeCommandBuffers", &ctx->fn.freeCB) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkBeginCommandBuffer", &ctx->fn.beginCB) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkEndCommandBuffer", &ctx->fn.endCB) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdBindPipeline", &ctx->fn.cmdBindPipe) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdBindDescriptorSets", &ctx->fn.cmdBindDS) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdPushConstants", &ctx->fn.cmdPushConst) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdDispatch", &ctx->fn.cmdDispatch) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdCopyBuffer", &ctx->fn.cmdCopyBuf) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdFillBuffer", &ctx->fn.cmdFillBuf) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCmdPipelineBarrier", &ctx->fn.cmdBarrier) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkCreateFence", &ctx->fn.createFence) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDestroyFence", &ctx->fn.destroyFence) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkResetFences", &ctx->fn.resetFences) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkWaitForFences", &ctx->fn.waitFences) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkQueueSubmit", &ctx->fn.queueSubmit) ||
      !nla_vk_load_dev(&ctx->fn, ctx->dev, "vkDeviceWaitIdle", &ctx->fn.devWaitIdle)) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  ctx->fn.getDevQueue(ctx->dev, ctx->qfam, 0U, &ctx->queue);

  if (verbose > 2) {
    uint64_t dev_bytes = 0;
    for (i = 0; i < ctx->mem_props.memoryHeapCount; i++)
      if ((ctx->mem_props.memoryHeaps[i].flags & 1U) != 0U)
        dev_bytes += ctx->mem_props.memoryHeaps[i].size;
    printf("# siqs Lanczos Vulkan GPU: %s (Vulkan %u.%u, subgroup=%u%s, deviceHeap=%.1f GiB)\n",
           best_props.deviceName,
           (best_props.apiVersion >> 22) & 0x7fU,
           (best_props.apiVersion >> 12) & 0x3ffU,
           ctx->use_wave32 ? 32U : best_sg,
           ctx->use_wave32 ? " [ctrl]" : "",
           (double)dev_bytes / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);
  }

  for (i = 0; i < NLA_VK_MAX_BIND; i++) {
    binds[i].binding = i;
    binds[i].descriptorType = NLA_VK_DESC_STORAGE_BUF;
    binds[i].descriptorCount = 1U;
    binds[i].stageFlags = NLA_VK_STAGE_COMPUTE;
    binds[i].pImmutableSamplers = NULL;
  }
  memset(&dslci, 0, sizeof(dslci));
  dslci.sType = NLA_VK_STYPE_DSL_CI;
  dslci.bindingCount = NLA_VK_MAX_BIND;
  dslci.pBindings = binds;
  if (ctx->fn.createDSL(ctx->dev, &dslci, NULL, &ctx->dsl) != 0) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  pr.stageFlags = NLA_VK_STAGE_COMPUTE;
  pr.offset = 0U;
  pr.size = 16U;
  memset(&plci, 0, sizeof(plci));
  plci.sType = NLA_VK_STYPE_PIPE_LAYOUT_CI;
  plci.setLayoutCount = 1U;
  plci.pSetLayouts = &ctx->dsl;
  plci.pushConstantRangeCount = 1U;
  plci.pPushConstantRanges = &pr;
  if (ctx->fn.createPipeLayout(ctx->dev, &plci, NULL, &ctx->pl) != 0) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  memset(&cpci, 0, sizeof(cpci));
  cpci.sType = NLA_VK_STYPE_CPOOL_CI;
  cpci.flags = NLA_VK_CPOOL_RESET_BIT;
  cpci.queueFamilyIndex = ctx->qfam;
  memset(&fci, 0, sizeof(fci));
  fci.sType = NLA_VK_STYPE_FENCE_CI;
  if (ctx->fn.createCPool(ctx->dev, &cpci, NULL, &ctx->cpool) != 0 ||
      ctx->fn.createFence(ctx->dev, &fci, NULL, &ctx->fence) != 0) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }

  ctx->p_dense_partial = nla_vk_make_pipe(ctx, nla_vk_spv_dense_fwd_partial, sizeof(nla_vk_spv_dense_fwd_partial), 0);
  ctx->p_dense_reduce  = nla_vk_make_pipe(ctx, nla_vk_spv_dense_fwd_reduce_tbl, sizeof(nla_vk_spv_dense_fwd_reduce_tbl), 0);
  ctx->p_csr_tg        = nla_vk_make_pipe(ctx, nla_vk_spv_csr_spmv_tg, sizeof(nla_vk_spv_csr_spmv_tg), 1);
  ctx->p_csr_s32       = nla_vk_make_pipe(ctx, nla_vk_spv_csr_spmv_simd32, sizeof(nla_vk_spv_csr_spmv_simd32), 1);
  ctx->p_csr_s16       = nla_vk_make_pipe(ctx, nla_vk_spv_csr_spmv_simd16, sizeof(nla_vk_spv_csr_spmv_simd16), 1);
  ctx->p_csr_s8        = nla_vk_make_pipe(ctx, nla_vk_spv_csr_spmv_simd8, sizeof(nla_vk_spv_csr_spmv_simd8), 1);
  ctx->p_csc_s16       = nla_vk_make_pipe(ctx, nla_vk_spv_csc_spmv_simd16, sizeof(nla_vk_spv_csc_spmv_simd16), 1);
  ctx->p_dense_extra   = nla_vk_make_pipe(ctx, nla_vk_spv_dense_trans_extra, sizeof(nla_vk_spv_dense_trans_extra), 0);
  ctx->p_inner_both_p  = nla_vk_make_pipe(ctx, nla_vk_spv_inner_both_partial, sizeof(nla_vk_spv_inner_both_partial), 0);
  ctx->p_inner_both_r  = nla_vk_make_pipe(ctx, nla_vk_spv_inner_both_reduce, sizeof(nla_vk_spv_inner_both_reduce), 0);
  ctx->p_inner_s_p     = nla_vk_make_pipe(ctx, nla_vk_spv_inner_single_partial, sizeof(nla_vk_spv_inner_single_partial), 0);
  ctx->p_inner_s_r     = nla_vk_make_pipe(ctx, nla_vk_spv_inner_single_reduce, sizeof(nla_vk_spv_inner_single_reduce), 0);
  ctx->p_vec_update    = nla_vk_make_pipe(ctx, nla_vk_spv_vec_update_fused, sizeof(nla_vk_spv_vec_update_fused), 0);
  ctx->p_ss_u16        = nla_vk_make_pipe(ctx, nla_vk_spv_spmv_segscan_u16, sizeof(nla_vk_spv_spmv_segscan_u16), 1);
  ctx->p_ss_packed     = nla_vk_make_pipe(ctx, nla_vk_spv_spmv_segscan_packed, sizeof(nla_vk_spv_spmv_segscan_packed), 1);

  if (!ctx->p_dense_partial || !ctx->p_dense_reduce || !ctx->p_csr_tg ||
      !ctx->p_csr_s32 || !ctx->p_csr_s16 || !ctx->p_csr_s8 ||
      !ctx->p_csc_s16 || !ctx->p_dense_extra || !ctx->p_inner_both_p ||
      !ctx->p_inner_both_r || !ctx->p_inner_s_p || !ctx->p_inner_s_r ||
      !ctx->p_vec_update || !ctx->p_ss_u16 || !ctx->p_ss_packed) {
    nla_vk_ctx_destroy(ctx);
    return 0;
  }
  return 1;
}

static int nla_vk_upload_trows(const nla_vk_ctx_t *ctx, const uint32_t *off,
                               uint32_t nrows, uint64_t nnz,
                               nla_vk_buf_t *out) {
  uint32_t wi = (uint32_t)NLA_VK_WARP_ITEMS;
  uint32_t nwarps, tw, tr = 0U;
  uint32_t *trows;
  int ok;
  if (nnz == 0)
    return 1;
  nwarps = (uint32_t)(((nnz - 1U) / wi) + 1U);
  trows = (uint32_t *)malloc((size_t)nwarps * sizeof(*trows));
  if (trows == NULL)
    return 0;
  for (tw = 0U; tw < nwarps; tw++) {
    uint32_t j = tw * wi;
    while (tr + 1U < nrows && off[tr + 1U] <= j)
      tr++;
    trows[tw] = tr;
  }
  ok = nla_vk_upload(ctx, trows, (size_t)nwarps * 4U, out);
  free(trows);
  return ok;
}

static uint32_t nla_vk_bits_for_span(uint32_t span) {
  uint32_t b = 1U;
  if (span <= 2U) return 1U;
  while (b < 24U && (1U << b) < span)
    b++;
  return ((1U << b) >= span) ? b : 0U;
}

static int nla_vk_upload_packed_stripe(const nla_vk_ctx_t *ctx,
                                       const uint32_t *off,
                                       const uint32_t *raw_idx,
                                       uint32_t nrows, uint64_t nnz,
                                       uint32_t x_base, uint32_t span,
                                       nla_vk_buf_t *buf_off,
                                       nla_vk_buf_t *buf_rids,
                                       nla_vk_buf_t *buf_idx,
                                       nla_vk_buf_t *buf_trows,
                                       uint32_t *bits_out) {
  uint32_t bits, r, ne = 0U;
  uint32_t *coff = NULL, *rids = NULL, *packed = NULL;
  uint64_t j, nblocks, nwords;
  int ok = 0;

  *bits_out = 0U;
  if (nnz == 0)
    return 1;
  bits = nla_vk_bits_for_span(span);
  if (bits == 0U || bits > 24U)
    return 0;

  for (r = 0; r < nrows; r++)
    if (off[r + 1U] > off[r])
      ne++;
  coff = (uint32_t *)malloc(((size_t)ne + 1U) * sizeof(*coff));
  rids = (uint32_t *)malloc((size_t)(ne ? ne : 1U) * sizeof(*rids));
  nblocks = (nnz + 31U) >> 5;
  nwords = nblocks * (uint64_t)bits + 1U;
  if (nwords * 4U > (uint64_t)(UINT32_MAX - 256U)) {
    free(rids);
    free(coff);
    return 0;
  }
  packed = (uint32_t *)calloc((size_t)nwords, sizeof(*packed));
  if (coff == NULL || rids == NULL || packed == NULL) {
    free(packed);
    free(rids);
    free(coff);
    return 0;
  }

  {
    uint32_t k = 0U;
    coff[0] = 0U;
    for (r = 0; r < nrows; r++) {
      if (off[r + 1U] > off[r]) {
        rids[k] = r;
        coff[k + 1U] = off[r + 1U];
        k++;
      }
    }
  }

  for (j = 0; j < nnz; j++) {
    uint32_t v = raw_idx[j] - x_base;
    uint32_t bit = (uint32_t)(j & 31U) * bits;
    uint32_t w = (uint32_t)((j >> 5) * (uint64_t)bits + (bit >> 5));
    uint32_t sh = bit & 31U;
    packed[w] |= v << sh;
    if (sh + bits > 32U)
      packed[w + 1U] |= v >> (32U - sh);
  }

  ok = nla_vk_upload(ctx, coff, ((size_t)ne + 1U) * 4U, buf_off) &&
       nla_vk_upload(ctx, rids, (size_t)(ne ? ne : 1U) * 4U, buf_rids) &&
       nla_vk_upload(ctx, packed, (size_t)nwords * 4U, buf_idx) &&
       nla_vk_upload_trows(ctx, coff, ne, nnz, buf_trows);
  free(packed);
  free(rids);
  free(coff);
  if (ok)
    *bits_out = bits;
  return ok;
}

static int nla_vk_upload_matrix(nla_vk_ctx_t *ctx,
                                const nla_matrix_t *matrix, int verbose) {
  uint32_t ncols, srows, csr_w, csr_ns, u16_limit, tail_rows, csc_w, csc_ns;
  uint32_t csc_tail_base;
  uint32_t s, c, r;
  uint64_t total_sparse = 0, u16_nnz = 0;
  size_t *rs_pos = NULL, *u32_pos = NULL;

  if (matrix->packed || matrix->dense_bits == NULL ||
      (matrix->csc_rows == NULL && matrix->owned_cols == NULL) ||
      matrix->sparse_rows == 0 || matrix->ncols == 0 ||
      matrix->ncols > UINT32_MAX || matrix->sparse_rows > UINT32_MAX)
    return 0;

  ncols = (uint32_t)matrix->ncols;
  srows = (uint32_t)matrix->sparse_rows;
  u16_limit = (srows < 65536U) ? srows : 65536U;
  tail_rows = srows - u16_limit;

  if (ctx->use_flat_packed) {
    csr_w = (NLA_VK_CSR_COLS > 0U) ? (uint32_t)NLA_VK_CSR_COLS : (384U * 1024U);
    csc_w = (NLA_VK_CSC_ROWS > 0U) ? (uint32_t)NLA_VK_CSC_ROWS : (384U * 1024U);
    if (csr_w > (1U << 24) || csc_w > (1U << 24))
      ctx->use_flat_packed = 0;
  }
  if (ctx->use_flat_packed) {
    csr_ns = (csr_w >= ncols) ? 1U : (((ncols - 1U) / csr_w) + 1U);
    if (tail_rows == 0U) {
      csc_w = 1U;
      csc_tail_base = 0U;
      csc_ns = 0U;
    } else {
      if (csc_w > tail_rows)
        csc_w = tail_rows;
      csc_tail_base = 0U;
      csc_ns = ((tail_rows - 1U) / csc_w) + 1U;
    }
  } else {
    csr_w = (NLA_VK_CSR_COLS > 0U) ? (uint32_t)NLA_VK_CSR_COLS : (256U * 1024U);
    csr_ns = (csr_w >= ncols) ? 1U : (((ncols - 1U) / csr_w) + 1U);
    /* Above 1.5M tail rows (w_in > 24 MiB), split the 1 MiB u16 head into its
     * own L2-resident pass and stripe the u32 tail at 768k rows (12 MiB) so
     * random w_in gathers do not evict u16 from a 4 MiB L2 or thrash a 32 MiB
     * last-level cache. */
    if (NLA_VK_CSC_ROWS > 0U) {
      csc_w = (uint32_t)NLA_VK_CSC_ROWS;
      if (tail_rows > 0U && csc_w > tail_rows)
        csc_w = tail_rows;
    } else if (tail_rows > 1500000U) {
      csc_w = 768U * 1024U;
    } else {
      csc_w = tail_rows ? tail_rows : 1U;
    }
    if (NLA_VK_CSC_SPLIT_U16 >= 0) {
      csc_tail_base = (NLA_VK_CSC_SPLIT_U16 != 0 && u16_limit > 0U &&
                       tail_rows > 0U) ? 1U : 0U;
    } else {
      csc_tail_base = (tail_rows > 1500000U && u16_limit > 0U) ? 1U : 0U;
    }
    csc_ns = csc_tail_base +
             ((tail_rows == 0U || csc_w >= tail_rows)
                ? 1U : (((tail_rows - 1U) / csc_w) + 1U));
  }
  if (csr_ns > NLA_VK_MAX_STRIPES || csc_ns > NLA_VK_MAX_STRIPES)
    return 0;

  ctx->ncols = ncols;
  ctx->sparse_rows = srows;
  ctx->dense_slabs = matrix->dense_slabs;
  ctx->dense_groups = (matrix->dense_slabs <= 4U) ? 512U : 256U;
  ctx->inner_groups = 512U;
  ctx->csr_nstripes = csr_ns;
  ctx->csc_nstripes = csc_ns;
  ctx->use_u16_csc = (u16_limit > 0U);

  if (matrix->csc_rows != NULL) {
    rs_pos = (size_t *)malloc((size_t)matrix->csc_nslabs * sizeof(*rs_pos));
    if (rs_pos == NULL)
      return 0;
    memcpy(rs_pos, matrix->csc_slab_off,
           (size_t)matrix->csc_nslabs * sizeof(*rs_pos));
    if (matrix->csc_u32_rows != NULL) {
      u32_pos = (size_t *)malloc((size_t)matrix->csc_u32_nstripes *
                                 sizeof(*u32_pos));
      if (u32_pos == NULL) {
        free(rs_pos);
        return 0;
      }
      memcpy(u32_pos, matrix->csc_u32_stripe_off,
             (size_t)matrix->csc_u32_nstripes * sizeof(*u32_pos));
    }
  }

  /* 1. Build 256k-col striped CSR */
  for (s = 0; s < csr_ns; s++) {
    uint32_t c0 = s * csr_w;
    uint32_t c1 = (s + 1U < csr_ns) ? (c0 + csr_w) : ncols;
    uint32_t *off = (uint32_t *)calloc((size_t)srows + 1U, sizeof(*off));
    uint32_t *cur = NULL, *ccols = NULL;
    uint64_t snnz = 0;
    uint32_t b0 = 0, b1 = 0, b2 = 0;
    int ok;
    if (off == NULL) {
      free(u32_pos);
      free(rs_pos);
      return 0;
    }

    if (matrix->csc_rows != NULL) {
      unsigned long sl, st;
      for (sl = 0; sl < matrix->csc_nslabs; sl++) {
        uint32_t rbase = (uint32_t)(sl * NLA_U16_SLAB_SIZE);
        size_t pos = rs_pos[sl];
        const uint16_t *cnt = matrix->csc_counts + (size_t)sl * (size_t)ncols;
        const uint16_t *rows16 = matrix->csc_rows;
        for (c = c0; c < c1; c++) {
          uint32_t k, w = cnt[c];
          snnz += w;
          for (k = 0; k < w; k++)
            off[rbase + rows16[pos++] + 1U]++;
        }
      }
      if (matrix->csc_u32_rows != NULL) {
        for (st = 0; st < matrix->csc_u32_nstripes; st++) {
          size_t pos = u32_pos[st];
          const uint32_t *cnt =
              matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
          const uint32_t *rows32 = matrix->csc_u32_rows;
          for (c = c0; c < c1; c++) {
            uint32_t k, w = cnt[c];
            snnz += w;
            for (k = 0; k < w; k++)
              off[rows32[pos++] + 1U]++;
          }
        }
      }
    } else {
      for (c = c0; c < c1; c++) {
        uint32_t k, w = matrix->owned_cols[c].weight;
        const uint32_t *d = matrix->owned_cols[c].data;
        snnz += w;
        for (k = 0; k < w; k++)
          off[d[k] + 1U]++;
      }
    }
    if (snnz > (uint64_t)(UINT32_MAX - 256U) ||
        snnz * 4U > (uint64_t)(UINT32_MAX - 256U)) {
      free(off);
      free(u32_pos);
      free(rs_pos);
      return 0;
    }
    for (r = 0; r < srows; r++)
      off[r + 1U] += off[r];
    total_sparse += snnz;

    for (r = 0; r < srows; r++) {
      uint32_t deg = off[r + 1U] - off[r];
      if (deg >= 2048U) b0 = r + 1U;
      if (deg >= 64U)   b1 = r + 1U;
      if (deg >= 20U)   b2 = r + 1U;
    }
    if (b1 < b0) b1 = b0;
    if (b2 < b1) b2 = b1;
    ctx->stripe_band[s][0] = b0;
    ctx->stripe_band[s][1] = b1;
    ctx->stripe_band[s][2] = b2;

    cur = (uint32_t *)malloc((size_t)srows * sizeof(*cur));
    ccols = (uint32_t *)malloc((size_t)(snnz ? snnz : 1U) * sizeof(*ccols));
    if (cur == NULL || ccols == NULL) {
      free(ccols);
      free(cur);
      free(off);
      free(u32_pos);
      free(rs_pos);
      return 0;
    }
    memcpy(cur, off, (size_t)srows * sizeof(*cur));

    if (matrix->csc_rows != NULL) {
      unsigned long sl, st;
      for (sl = 0; sl < matrix->csc_nslabs; sl++) {
        uint32_t rbase = (uint32_t)(sl * NLA_U16_SLAB_SIZE);
        size_t pos = rs_pos[sl];
        const uint16_t *cnt = matrix->csc_counts + (size_t)sl * (size_t)ncols;
        const uint16_t *rows16 = matrix->csc_rows;
        for (c = c0; c < c1; c++) {
          uint32_t k, w = cnt[c];
          for (k = 0; k < w; k++)
            ccols[cur[rbase + rows16[pos++]]++] = c;
        }
        rs_pos[sl] = pos;
      }
      if (matrix->csc_u32_rows != NULL) {
        for (st = 0; st < matrix->csc_u32_nstripes; st++) {
          size_t pos = u32_pos[st];
          const uint32_t *cnt =
              matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
          const uint32_t *rows32 = matrix->csc_u32_rows;
          for (c = c0; c < c1; c++) {
            uint32_t k, w = cnt[c];
            for (k = 0; k < w; k++)
              ccols[cur[rows32[pos++]]++] = c;
          }
          u32_pos[st] = pos;
        }
      }
    } else {
      for (c = c0; c < c1; c++) {
        uint32_t k, w = matrix->owned_cols[c].weight;
        const uint32_t *d = matrix->owned_cols[c].data;
        for (k = 0; k < w; k++)
          ccols[cur[d[k]]++] = c;
      }
    }
    free(cur);

    ctx->csr_nnz[s] = (uint32_t)snnz;
    ctx->csr_xbase[s] = c0;
    if (ctx->use_flat_packed) {
      ok = nla_vk_upload_packed_stripe(ctx, off, ccols, srows, snnz,
                                       c0, c1 - c0,
                                       &ctx->buf_csr_off[s],
                                       &ctx->buf_csr_rids[s],
                                       &ctx->buf_csr_cols[s],
                                       &ctx->buf_csr_trows[s],
                                       &ctx->csr_bits[s]);
    } else {
      ok = nla_vk_upload(ctx, off, ((size_t)srows + 1U) * 4U, &ctx->buf_csr_off[s]) &&
           nla_vk_upload(ctx, ccols, (size_t)snnz * 4U, &ctx->buf_csr_cols[s]);
    }
    free(ccols);
    free(off);
    if (!ok) {
      free(u32_pos);
      free(rs_pos);
      return 0;
    }
  }

  /* 2. Build hybrid u16 head (rows < 65536, packed as u32 pairs) + striped u32 tail CSC */
  {
    uint32_t *off16 = (uint32_t *)calloc((size_t)ncols + 1U, sizeof(*off16));
    uint16_t *rows16_out = NULL;
    uint32_t *tail_off[NLA_VK_MAX_STRIPES];
    uint32_t *tail_rows_out[NLA_VK_MAX_STRIPES];
    uint64_t tail_cnt[NLA_VK_MAX_STRIPES];
    uint64_t pos16 = 0;
    size_t u16_pad;
    memset(tail_off, 0, sizeof(tail_off));
    memset(tail_rows_out, 0, sizeof(tail_rows_out));
    memset(tail_cnt, 0, sizeof(tail_cnt));
    if (off16 == NULL) {
      free(u32_pos);
      free(rs_pos);
      return 0;
    }
    for (s = 0; s < csc_ns; s++) {
      tail_off[s] = (uint32_t *)calloc((size_t)ncols + 1U, sizeof(uint32_t));
      if (tail_off[s] == NULL)
        goto csc_fail;
    }

    if (matrix->csc_rows != NULL) {
      unsigned long sl, st;
      for (sl = 0; sl < matrix->csc_nslabs; sl++) {
        uint32_t rbase = (uint32_t)(sl * NLA_U16_SLAB_SIZE);
        size_t pos = matrix->csc_slab_off[sl];
        const uint16_t *cnt = matrix->csc_counts + (size_t)sl * (size_t)ncols;
        const uint16_t *r16 = matrix->csc_rows;
        for (c = 0; c < ncols; c++) {
          uint32_t k, w = cnt[c];
          for (k = 0; k < w; k++) {
            uint32_t rv = rbase + r16[pos++];
            if (rv < u16_limit) { off16[c + 1U]++; u16_nnz++; }
            else {
              uint32_t ts = csc_tail_base + (rv - u16_limit) / csc_w;
              tail_off[ts][c + 1U]++;
              tail_cnt[ts]++;
            }
          }
        }
      }
      if (matrix->csc_u32_rows != NULL) {
        for (st = 0; st < matrix->csc_u32_nstripes; st++) {
          size_t pos = matrix->csc_u32_stripe_off[st];
          const uint32_t *cnt =
              matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
          const uint32_t *r32 = matrix->csc_u32_rows;
          for (c = 0; c < ncols; c++) {
            uint32_t k, w = cnt[c];
            for (k = 0; k < w; k++) {
              uint32_t rv = r32[pos++];
              if (rv < u16_limit) { off16[c + 1U]++; u16_nnz++; }
              else {
                uint32_t ts = csc_tail_base + (rv - u16_limit) / csc_w;
                tail_off[ts][c + 1U]++;
                tail_cnt[ts]++;
              }
            }
          }
        }
      }
    } else {
      for (c = 0; c < ncols; c++) {
        uint32_t k, w = matrix->owned_cols[c].weight;
        const uint32_t *d = matrix->owned_cols[c].data;
        for (k = 0; k < w; k++) {
          uint32_t rv = d[k];
          if (rv < u16_limit) { off16[c + 1U]++; u16_nnz++; }
          else {
            uint32_t ts = csc_tail_base + (rv - u16_limit) / csc_w;
            tail_off[ts][c + 1U]++;
            tail_cnt[ts]++;
          }
        }
      }
    }

    if (u16_nnz > (uint64_t)(UINT32_MAX - 16U) ||
        u16_nnz * 2U > (uint64_t)(UINT32_MAX - 16U))
      goto csc_fail;
    for (c = 0; c < ncols; c++)
      off16[c + 1U] += off16[c];
    u16_pad = (size_t)((u16_nnz + 1U) & ~UINT64_C(1));
    if (u16_pad == 0) u16_pad = 2U;
    rows16_out = (uint16_t *)calloc(u16_pad, sizeof(*rows16_out));
    if (rows16_out == NULL)
      goto csc_fail;
    for (s = 0; s < csc_ns; s++) {
      if (tail_cnt[s] > (uint64_t)(UINT32_MAX - 16U) ||
          tail_cnt[s] * 4U > (uint64_t)(UINT32_MAX - 16U))
        goto csc_fail;
      for (c = 0; c < ncols; c++)
        tail_off[s][c + 1U] += tail_off[s][c];
      tail_rows_out[s] = (uint32_t *)malloc(
          (size_t)(tail_cnt[s] ? tail_cnt[s] : 1U) * sizeof(uint32_t));
      if (tail_rows_out[s] == NULL)
        goto csc_fail;
    }

    if (matrix->csc_rows != NULL) {
      unsigned long sl, st;
      uint32_t *cur16 = (uint32_t *)malloc((size_t)ncols * sizeof(uint32_t));
      uint32_t *cur32[NLA_VK_MAX_STRIPES];
      memset(cur32, 0, sizeof(cur32));
      if (cur16 == NULL)
        goto csc_fail;
      memcpy(cur16, off16, (size_t)ncols * sizeof(uint32_t));
      for (s = 0; s < csc_ns; s++) {
        cur32[s] = (uint32_t *)malloc((size_t)ncols * sizeof(uint32_t));
        if (cur32[s] == NULL) {
          uint32_t j;
          for (j = 0; j < s; j++) free(cur32[j]);
          free(cur16);
          goto csc_fail;
        }
        memcpy(cur32[s], tail_off[s], (size_t)ncols * sizeof(uint32_t));
      }
      for (sl = 0; sl < matrix->csc_nslabs; sl++) {
        uint32_t rbase = (uint32_t)(sl * NLA_U16_SLAB_SIZE);
        size_t pos = matrix->csc_slab_off[sl];
        const uint16_t *cnt = matrix->csc_counts + (size_t)sl * (size_t)ncols;
        const uint16_t *r16 = matrix->csc_rows;
        for (c = 0; c < ncols; c++) {
          uint32_t k, w = cnt[c];
          for (k = 0; k < w; k++) {
            uint32_t rv = rbase + r16[pos++];
            if (rv < u16_limit)
              rows16_out[cur16[c]++] = (uint16_t)rv;
            else {
              uint32_t ts = csc_tail_base + (rv - u16_limit) / csc_w;
              tail_rows_out[ts][cur32[ts][c]++] = rv;
            }
          }
        }
      }
      if (matrix->csc_u32_rows != NULL) {
        for (st = 0; st < matrix->csc_u32_nstripes; st++) {
          size_t pos = matrix->csc_u32_stripe_off[st];
          const uint32_t *cnt =
              matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
          const uint32_t *r32 = matrix->csc_u32_rows;
          for (c = 0; c < ncols; c++) {
            uint32_t k, w = cnt[c];
            for (k = 0; k < w; k++) {
              uint32_t rv = r32[pos++];
              if (rv < u16_limit)
                rows16_out[cur16[c]++] = (uint16_t)rv;
              else {
                uint32_t ts = csc_tail_base + (rv - u16_limit) / csc_w;
                tail_rows_out[ts][cur32[ts][c]++] = rv;
              }
            }
          }
        }
      }
      for (s = 0; s < csc_ns; s++) free(cur32[s]);
      free(cur16);
    } else {
      uint64_t tail_pos[NLA_VK_MAX_STRIPES];
      memset(tail_pos, 0, sizeof(tail_pos));
      for (c = 0; c < ncols; c++) {
        uint32_t k, w = matrix->owned_cols[c].weight;
        const uint32_t *d = matrix->owned_cols[c].data;
        for (k = 0; k < w; k++) {
          uint32_t rv = d[k];
          if (rv < u16_limit)
            rows16_out[pos16++] = (uint16_t)rv;
          else {
            uint32_t ts = csc_tail_base + (rv - u16_limit) / csc_w;
            tail_rows_out[ts][tail_pos[ts]++] = rv;
          }
        }
      }
    }

    ctx->csc_u16_nnz = (uint32_t)u16_nnz;
    if (!nla_vk_upload(ctx, off16, ((size_t)ncols + 1U) * 4U, &ctx->buf_csc_u16_off) ||
        !nla_vk_upload(ctx, rows16_out, u16_pad * 2U, &ctx->buf_csc_u16_rows) ||
        (ctx->use_flat_packed &&
         !nla_vk_upload_trows(ctx, off16, ncols, u16_nnz, &ctx->buf_csc_u16_trows)))
      goto csc_fail;
    free(rows16_out); rows16_out = NULL;
    free(off16);      off16 = NULL;
    for (s = 0; s < csc_ns; s++) {
      int ok;
      ctx->csc_u32_nnz[s] = (uint32_t)tail_cnt[s];
      if (ctx->use_flat_packed) {
        uint32_t r0 = u16_limit + s * csc_w;
        uint32_t span = (s + 1U < csc_ns) ? csc_w : (srows - r0);
        ctx->csc_u32_xbase[s] = r0;
        ok = nla_vk_upload_packed_stripe(ctx, tail_off[s], tail_rows_out[s],
                                         ncols, tail_cnt[s], r0, span,
                                         &ctx->buf_csc_u32_off[s],
                                         &ctx->buf_csc_u32_rids[s],
                                         &ctx->buf_csc_u32_rows[s],
                                         &ctx->buf_csc_u32_trows[s],
                                         &ctx->csc_u32_bits[s]);
      } else {
        ok = nla_vk_upload(ctx, tail_off[s], ((size_t)ncols + 1U) * 4U,
                           &ctx->buf_csc_u32_off[s]) &&
             nla_vk_upload(ctx, tail_rows_out[s], (size_t)tail_cnt[s] * 4U,
                           &ctx->buf_csc_u32_rows[s]);
      }
      free(tail_rows_out[s]); tail_rows_out[s] = NULL;
      free(tail_off[s]);      tail_off[s] = NULL;
      if (!ok)
        goto csc_fail;
    }
    goto csc_done;

  csc_fail:
    for (s = 0; s < csc_ns; s++) {
      free(tail_rows_out[s]);
      free(tail_off[s]);
    }
    free(rows16_out);
    free(off16);
    free(u32_pos);
    free(rs_pos);
    return 0;
  }

csc_done:
  free(u32_pos);
  free(rs_pos);

  if (verbose > 2) {
    if (ctx->use_flat_packed) {
      printf("# siqs Lanczos Vulkan stripes: csr=%u (w=%uk, packed), "
             "csc=%u+u16 (u16=%lu [%.1f%%], tail_w=%uk, packed), dense_slabs=%u\n",
             csr_ns, csr_w / 1024U, csc_ns,
             (unsigned long)u16_nnz,
             total_sparse ? 100.0 * (double)u16_nnz / (double)total_sparse : 0.0,
             tail_rows ? (csc_w / 1024U) : 0U, ctx->dense_slabs);
    } else {
      uint32_t rc = (csr_ns > 1U && srows > 1500000U)
                      ? (uint32_t)NLA_VK_CSR_ROW_CHUNK : srows;
      if (rc == 0U || rc >= srows) rc = srows;
      printf("# siqs Lanczos Vulkan stripes: csr=%u (w=%uk, rc=%uk), csc=%u "
             "(u16=%lu [%.1f%%]%s, tail_w=%uk), dense_slabs=%u\n",
             csr_ns, csr_w / 1024U, (rc + 1023U) / 1024U, csc_ns,
             (unsigned long)u16_nnz,
             total_sparse ? 100.0 * (double)u16_nnz / (double)total_sparse : 0.0,
             csc_tail_base ? " split" : "",
             csc_w / 1024U, ctx->dense_slabs);
    }
    fflush(stdout);
  }

  return
    nla_vk_upload(ctx, matrix->dense_bits,
                  (size_t)ctx->dense_slabs * (size_t)ncols * 8U,
                  &ctx->buf_dense_bits) &&
    nla_vk_upload(ctx, NULL,
                  (size_t)ctx->dense_slabs * ctx->dense_groups * 64U * 16U,
                  &ctx->buf_dense_part) &&
    nla_vk_upload(ctx, NULL,
                  (size_t)ctx->dense_slabs * 256U * 16U,
                  &ctx->buf_dense_tbl) &&
    nla_vk_upload(ctx, NULL, (size_t)srows * 16U, &ctx->buf_w) &&
    nla_vk_upload(ctx, NULL, (size_t)ctx->inner_groups * 128U * 16U,
                  &ctx->buf_inner_p1) &&
    nla_vk_upload(ctx, NULL, (size_t)ctx->inner_groups * 128U * 16U,
                  &ctx->buf_inner_p2) &&
    nla_vk_upload(ctx, NULL, (size_t)ctx->inner_groups * 128U * 16U,
                  &ctx->buf_inner_p3) &&
    nla_vk_buf_create(ctx, 384U * 16U, NLA_VK_BUF_STORAGE,
                      NLA_VK_MEM_HOST_VISIBLE | NLA_VK_MEM_HOST_COHERENT,
                      NLA_VK_MEM_HOST_CACHED, 1, &ctx->buf_inner_out) &&
    nla_vk_buf_create(ctx, (uint64_t)sizeof(nla_v_update_p_t), NLA_VK_BUF_STORAGE,
                      NLA_VK_MEM_HOST_VISIBLE | NLA_VK_MEM_HOST_COHERENT,
                      NLA_VK_MEM_DEVICE_LOCAL, 1, &ctx->buf_update);
}

static nla_vk_handle_t nla_vk_make_ds(const nla_vk_ctx_t *ctx,
                                      nla_vk_handle_t dpool,
                                      const nla_vk_handle_t *bufs,
                                      uint32_t nbufs) {
  nla_vk_ds_alloc_t da;
  nla_vk_handle_t ds = NLA_VK_NULL;
  nla_vk_dbuf_info_t bi[NLA_VK_MAX_BIND];
  nla_vk_write_ds_t wr[NLA_VK_MAX_BIND];
  uint32_t i;

  memset(&da, 0, sizeof(da));
  da.sType = NLA_VK_STYPE_DS_ALLOC;
  da.descriptorPool = dpool;
  da.descriptorSetCount = 1U;
  da.pSetLayouts = &ctx->dsl;
  if (ctx->fn.allocDS(ctx->dev, &da, &ds) != 0)
    return NLA_VK_NULL;
  for (i = 0; i < nbufs; i++) {
    bi[i].buffer = bufs[i];
    bi[i].offset = 0;
    bi[i].range = NLA_VK_WHOLE_SIZE;
    memset(&wr[i], 0, sizeof(wr[i]));
    wr[i].sType = NLA_VK_STYPE_WRITE_DS;
    wr[i].dstSet = ds;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1U;
    wr[i].descriptorType = NLA_VK_DESC_STORAGE_BUF;
    wr[i].pBufferInfo = &bi[i];
  }
  ctx->fn.updateDS(ctx->dev, nbufs, wr, 0U, NULL);
  return ds;
}

static void nla_vk_cmd_compute_barrier(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb) {
  nla_vk_mem_barrier_t mb;
  mb.sType = NLA_VK_STYPE_MEM_BARRIER;
  mb.pNext = NULL;
  mb.srcAccessMask = NLA_VK_ACC_SHADER_W;
  mb.dstAccessMask = NLA_VK_ACC_SHADER_R | NLA_VK_ACC_SHADER_W;
  ctx->fn.cmdBarrier(cb, NLA_VK_PS_COMPUTE, NLA_VK_PS_COMPUTE, 0U,
                     1U, &mb, 0U, NULL, 0U, NULL);
}

static void nla_vk_dispatch_1d(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                               uint32_t groups) {
  if (groups <= 65535U) {
    ctx->fn.cmdDispatch(cb, groups, 1U, 1U);
  } else {
    uint32_t gy = ((groups - 1U) / 65535U) + 1U;
    ctx->fn.cmdDispatch(cb, 65535U, gy, 1U);
  }
}

static void nla_vk_cmd_csr_band(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                                nla_vk_handle_t ds, uint32_t r0, uint32_t r1,
                                uint32_t add, int width) {
  nla_v_band_p_t bp;
  nla_vk_handle_t pipe;
  uint32_t rpt;
  if (r1 <= r0)
    return;
  bp.row_begin = r0;
  bp.row_count = r1 - r0;
  bp.add_mode = add;
  bp.pad = 0;
  if (width == 256) {
    ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_csr_tg);
    ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
    ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(bp), &bp);
    nla_vk_dispatch_1d(ctx, cb, bp.row_count);
    return;
  }
  rpt = (width == 32) ? 8U : (width == 16 ? 16U : 32U);
  pipe = (width == 32) ? ctx->p_csr_s32
                       : (width == 16 ? ctx->p_csr_s16 : ctx->p_csr_s8);
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, pipe);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(bp), &bp);
  nla_vk_dispatch_1d(ctx, cb, ((bp.row_count - 1U) / rpt) + 1U);
}

static void nla_vk_cmd_fill_barrier(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb) {
  nla_vk_mem_barrier_t mb;
  mb.sType = NLA_VK_STYPE_MEM_BARRIER;
  mb.pNext = NULL;
  mb.srcAccessMask = NLA_VK_ACC_XFER_W;
  mb.dstAccessMask = NLA_VK_ACC_SHADER_R | NLA_VK_ACC_SHADER_W;
  ctx->fn.cmdBarrier(cb, NLA_VK_PS_TRANSFER, NLA_VK_PS_COMPUTE, 0U,
                     1U, &mb, 0U, NULL, 0U, NULL);
}

static void nla_vk_cmd_pre_fill_barrier(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb) {
  nla_vk_mem_barrier_t mb;
  mb.sType = NLA_VK_STYPE_MEM_BARRIER;
  mb.pNext = NULL;
  mb.srcAccessMask = NLA_VK_ACC_SHADER_W;
  mb.dstAccessMask = NLA_VK_ACC_XFER_W;
  ctx->fn.cmdBarrier(cb, NLA_VK_PS_COMPUTE, NLA_VK_PS_TRANSFER, 0U,
                     1U, &mb, 0U, NULL, 0U, NULL);
}

static int nla_vk_cmd_flat_u16(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                               nla_vk_handle_t dpool,
                               nla_vk_handle_t off_buf, nla_vk_handle_t idx_buf,
                               nla_vk_handle_t trows_buf, nla_vk_handle_t x_buf,
                               nla_vk_handle_t y_buf, uint32_t nnz) {
  nla_vk_handle_t b[5], ds;
  nla_v_flat_p_t fp;
  uint32_t wi = (uint32_t)NLA_VK_WARP_ITEMS;
  uint32_t nwarps;
  if (nnz == 0U)
    return 1;
  nwarps = ((nnz - 1U) / wi) + 1U;
  b[0] = off_buf;
  b[1] = idx_buf;
  b[2] = trows_buf;
  b[3] = x_buf;
  b[4] = y_buf;
  ds = nla_vk_make_ds(ctx, dpool, b, 5U);
  if (!ds)
    return 0;
  fp.total_nnz = nnz;
  fp.num_warps = nwarps;
  fp.warp_items = wi;
  fp.pad = 0U;
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_ss_u16);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(fp), &fp);
  nla_vk_dispatch_1d(ctx, cb, ((nwarps - 1U) / 8U) + 1U);
  return 1;
}

static int nla_vk_cmd_flat_packed(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                                  nla_vk_handle_t dpool,
                                  nla_vk_handle_t off_buf, nla_vk_handle_t rids_buf,
                                  nla_vk_handle_t idx_buf, nla_vk_handle_t trows_buf,
                                  nla_vk_handle_t x_buf, nla_vk_handle_t y_buf,
                                  uint32_t nnz, uint32_t bits, uint32_t x_base) {
  nla_vk_handle_t b[6], ds;
  nla_v_flat_p_t fp;
  uint32_t wi = (uint32_t)NLA_VK_WARP_ITEMS;
  uint32_t nwarps;
  if (nnz == 0U)
    return 1;
  nwarps = ((nnz - 1U) / wi) + 1U;
  b[0] = off_buf;
  b[1] = rids_buf;
  b[2] = idx_buf;
  b[3] = trows_buf;
  b[4] = x_buf;
  b[5] = y_buf;
  ds = nla_vk_make_ds(ctx, dpool, b, 6U);
  if (!ds)
    return 0;
  fp.total_nnz = nnz;
  fp.num_warps = nwarps;
  fp.warp_items = (bits << 24) | (wi & 0x00ffffffU);
  fp.pad = x_base;
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_ss_packed);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(fp), &fp);
  nla_vk_dispatch_1d(ctx, cb, ((nwarps - 1U) / 8U) + 1U);
  return 1;
}

static int nla_vk_rec_mul_sym(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                              nla_vk_handle_t dpool, nla_vk_handle_t buf_in,
                              nla_vk_handle_t buf_out) {
  uint32_t s;
  nla_vk_handle_t b[8], ds;

  if (ctx->dense_slabs > 0U) {
    nla_v_dense_p_t dp;
    dp.ncols = ctx->ncols;
    dp.dense_slabs = ctx->dense_slabs;
    dp.num_groups = ctx->dense_groups;
    dp.pad = 0U;

    b[0] = ctx->buf_dense_bits.buf;
    b[1] = buf_in;
    b[2] = ctx->buf_dense_part.buf;
    ds = nla_vk_make_ds(ctx, dpool, b, 3U);
    if (!ds) return 0;
    ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_dense_partial);
    ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
    ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(dp), &dp);
    ctx->fn.cmdDispatch(cb, ctx->dense_groups, (ctx->dense_slabs + 3U) / 4U, 1U);
    nla_vk_cmd_compute_barrier(ctx, cb);

    b[0] = ctx->buf_dense_part.buf;
    b[1] = ctx->buf_dense_tbl.buf;
    ds = nla_vk_make_ds(ctx, dpool, b, 2U);
    if (!ds) return 0;
    ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_dense_reduce);
    ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
    ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(dp), &dp);
    ctx->fn.cmdDispatch(cb, ctx->dense_slabs, 1U, 1U);
  }

  if (ctx->use_flat_packed) {
    ctx->fn.cmdFillBuf(cb, ctx->buf_w.buf, 0,
                       (uint64_t)ctx->sparse_rows * 16U, 0U);
    nla_vk_cmd_fill_barrier(ctx, cb);
    for (s = 0; s < ctx->csr_nstripes; s++) {
      if (!nla_vk_cmd_flat_packed(ctx, cb, dpool,
                                  ctx->buf_csr_off[s].buf,
                                  ctx->buf_csr_rids[s].buf,
                                  ctx->buf_csr_cols[s].buf,
                                  ctx->buf_csr_trows[s].buf,
                                  buf_in, ctx->buf_w.buf,
                                  ctx->csr_nnz[s], ctx->csr_bits[s],
                                  ctx->csr_xbase[s]))
        return 0;
      nla_vk_cmd_compute_barrier(ctx, cb);
    }

    if (ctx->dense_slabs > 0U) {
      nla_v_csc_p_t cp;
      cp.ncols = ctx->ncols;
      cp.dense_slabs = ctx->dense_slabs;
      /* add_mode=1 in dense_trans_extra overwrites buf_out with slabs 0..N-1. */
      cp.add_mode = 1U;
      cp.has_u16 = 0U;
      b[0] = ctx->buf_dense_bits.buf;
      b[1] = ctx->buf_dense_tbl.buf;
      b[2] = buf_out;
      ds = nla_vk_make_ds(ctx, dpool, b, 3U);
      if (!ds) return 0;
      ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_dense_extra);
      ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
      ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(cp), &cp);
      nla_vk_dispatch_1d(ctx, cb, ((ctx->ncols - 1U) / 1024U) + 1U);
      nla_vk_cmd_compute_barrier(ctx, cb);
    } else {
      nla_vk_cmd_pre_fill_barrier(ctx, cb);
      ctx->fn.cmdFillBuf(cb, buf_out, 0, (uint64_t)ctx->ncols * 16U, 0U);
      nla_vk_cmd_fill_barrier(ctx, cb);
    }

    if (ctx->use_u16_csc && ctx->csc_u16_nnz > 0U) {
      if (!nla_vk_cmd_flat_u16(ctx, cb, dpool,
                               ctx->buf_csc_u16_off.buf,
                               ctx->buf_csc_u16_rows.buf,
                               ctx->buf_csc_u16_trows.buf,
                               ctx->buf_w.buf, buf_out, ctx->csc_u16_nnz))
        return 0;
      nla_vk_cmd_compute_barrier(ctx, cb);
    }
    for (s = 0; s < ctx->csc_nstripes; s++) {
      if (ctx->csc_u32_nnz[s] == 0U)
        continue;
      if (!nla_vk_cmd_flat_packed(ctx, cb, dpool,
                                  ctx->buf_csc_u32_off[s].buf,
                                  ctx->buf_csc_u32_rids[s].buf,
                                  ctx->buf_csc_u32_rows[s].buf,
                                  ctx->buf_csc_u32_trows[s].buf,
                                  ctx->buf_w.buf, buf_out,
                                  ctx->csc_u32_nnz[s], ctx->csc_u32_bits[s],
                                  ctx->csc_u32_xbase[s]))
        return 0;
      nla_vk_cmd_compute_barrier(ctx, cb);
    }
    return 1;
  }

  {
    nla_vk_handle_t csr_ds[NLA_VK_MAX_STRIPES];
    uint32_t chunk = (ctx->csr_nstripes > 1U && ctx->sparse_rows > 1500000U)
                       ? (uint32_t)NLA_VK_CSR_ROW_CHUNK : ctx->sparse_rows;
    uint32_t rc0;
    if (chunk == 0U || chunk > ctx->sparse_rows)
      chunk = ctx->sparse_rows;
    for (s = 0; s < ctx->csr_nstripes; s++) {
      b[0] = ctx->buf_csr_off[s].buf;
      b[1] = ctx->buf_csr_cols[s].buf;
      b[2] = buf_in;
      b[3] = ctx->buf_w.buf;
      csr_ds[s] = nla_vk_make_ds(ctx, dpool, b, 4U);
      if (!csr_ds[s]) return 0;
    }
    for (rc0 = 0; rc0 < ctx->sparse_rows; ) {
      uint32_t rc1 = (ctx->sparse_rows - rc0 > chunk)
                       ? (rc0 + chunk) : ctx->sparse_rows;
      for (s = 0; s < ctx->csr_nstripes; s++) {
        uint32_t add = (s > 0U) ? 1U : 0U;
        uint32_t b0 = ctx->stripe_band[s][0];
        uint32_t b1 = ctx->stripe_band[s][1];
        uint32_t b2 = ctx->stripe_band[s][2];
        uint32_t r0, r1;
        r0 = rc0;
        r1 = (b0 < rc1) ? b0 : rc1;
        nla_vk_cmd_csr_band(ctx, cb, csr_ds[s], r0, r1, add, 256);
        r0 = (b0 > rc0) ? b0 : rc0;
        r1 = (b1 < rc1) ? b1 : rc1;
        nla_vk_cmd_csr_band(ctx, cb, csr_ds[s], r0, r1, add, 32);
        r0 = (b1 > rc0) ? b1 : rc0;
        r1 = (b2 < rc1) ? b2 : rc1;
        nla_vk_cmd_csr_band(ctx, cb, csr_ds[s], r0, r1, add, 16);
        r0 = (b2 > rc0) ? b2 : rc0;
        r1 = rc1;
        nla_vk_cmd_csr_band(ctx, cb, csr_ds[s], r0, r1, add, 8);
        nla_vk_cmd_compute_barrier(ctx, cb);
      }
      rc0 = rc1;
    }
  }

  {
    uint32_t tg = ((ctx->ncols - 1U) / 16U) + 1U;
    for (s = 0; s < ctx->csc_nstripes; s++) {
      nla_v_csc_p_t cp;
      cp.ncols = ctx->ncols;
      cp.dense_slabs = ctx->dense_slabs;
      cp.add_mode = (s > 0U) ? 1U : 0U;
      cp.has_u16 = (s == 0U && ctx->use_u16_csc) ? 1U : 0U;
      b[0] = ctx->buf_csc_u16_off.buf;
      b[1] = ctx->buf_csc_u16_rows.buf;
      b[2] = ctx->buf_csc_u32_off[s].buf;
      b[3] = ctx->buf_csc_u32_rows[s].buf;
      b[4] = ctx->buf_w.buf;
      b[5] = ctx->buf_dense_bits.buf;
      b[6] = ctx->buf_dense_tbl.buf;
      b[7] = buf_out;
      ds = nla_vk_make_ds(ctx, dpool, b, 8U);
      if (!ds) return 0;
      ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_csc_s16);
      ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
      ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(cp), &cp);
      nla_vk_dispatch_1d(ctx, cb, tg);
      nla_vk_cmd_compute_barrier(ctx, cb);
    }
    if (ctx->dense_slabs > 1U) {
      nla_v_csc_p_t cp;
      cp.ncols = ctx->ncols;
      cp.dense_slabs = ctx->dense_slabs;
      cp.add_mode = 0U;
      cp.has_u16 = 0U;
      b[0] = ctx->buf_dense_bits.buf;
      b[1] = ctx->buf_dense_tbl.buf;
      b[2] = buf_out;
      ds = nla_vk_make_ds(ctx, dpool, b, 3U);
      if (!ds) return 0;
      ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_dense_extra);
      ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
      ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(cp), &cp);
      nla_vk_dispatch_1d(ctx, cb, ((ctx->ncols - 1U) / 1024U) + 1U);
      nla_vk_cmd_compute_barrier(ctx, cb);
    }
  }
  return 1;
}

static int nla_vk_rec_inner_both(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                                 nla_vk_handle_t dpool, nla_vk_handle_t buf_a,
                                 nla_vk_handle_t buf_b) {
  nla_v_inner_p_t ip;
  nla_vk_handle_t b[4], ds;
  ip.ncols = ctx->ncols;
  ip.num_groups = ctx->inner_groups;
  ip.out_base = 0U;
  ip.pad = 0U;

  b[0] = buf_a;
  b[1] = buf_b;
  b[2] = ctx->buf_inner_p1.buf;
  b[3] = ctx->buf_inner_p2.buf;
  ds = nla_vk_make_ds(ctx, dpool, b, 4U);
  if (!ds) return 0;
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_inner_both_p);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(ip), &ip);
  ctx->fn.cmdDispatch(cb, ctx->inner_groups, 1U, 1U);
  nla_vk_cmd_compute_barrier(ctx, cb);

  b[0] = ctx->buf_inner_p1.buf;
  b[1] = ctx->buf_inner_p2.buf;
  b[2] = ctx->buf_inner_out.buf;
  ds = nla_vk_make_ds(ctx, dpool, b, 3U);
  if (!ds) return 0;
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_inner_both_r);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(ip), &ip);
  ctx->fn.cmdDispatch(cb, 1U, 1U, 1U);
  return 1;
}

static int nla_vk_rec_inner_single(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb,
                                   nla_vk_handle_t dpool, nla_vk_handle_t buf_a,
                                   nla_vk_handle_t buf_b, uint32_t out_base) {
  nla_v_inner_p_t ip;
  nla_vk_handle_t b[3], ds;
  ip.ncols = ctx->ncols;
  ip.num_groups = ctx->inner_groups;
  ip.out_base = out_base;
  ip.pad = 0U;

  b[0] = buf_a;
  b[1] = buf_b;
  b[2] = ctx->buf_inner_p3.buf;
  ds = nla_vk_make_ds(ctx, dpool, b, 3U);
  if (!ds) return 0;
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_inner_s_p);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(ip), &ip);
  ctx->fn.cmdDispatch(cb, ctx->inner_groups, 1U, 1U);
  nla_vk_cmd_compute_barrier(ctx, cb);

  b[0] = ctx->buf_inner_p3.buf;
  b[1] = ctx->buf_inner_out.buf;
  ds = nla_vk_make_ds(ctx, dpool, b, 2U);
  if (!ds) return 0;
  ctx->fn.cmdBindPipe(cb, NLA_VK_BIND_COMPUTE, ctx->p_inner_s_r);
  ctx->fn.cmdBindDS(cb, NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &ds, 0U, NULL);
  ctx->fn.cmdPushConst(cb, ctx->pl, NLA_VK_STAGE_COMPUTE, 0U, sizeof(ip), &ip);
  ctx->fn.cmdDispatch(cb, 1U, 1U, 1U);
  return 1;
}

static void nla_vk_cmd_host_read_barrier(const nla_vk_ctx_t *ctx, nla_vk_cb_t cb) {
  nla_vk_mem_barrier_t mb;
  mb.sType = NLA_VK_STYPE_MEM_BARRIER;
  mb.pNext = NULL;
  mb.srcAccessMask = NLA_VK_ACC_SHADER_W;
  mb.dstAccessMask = NLA_VK_ACC_HOST_R;
  ctx->fn.cmdBarrier(cb, NLA_VK_PS_COMPUTE, NLA_VK_PS_HOST, 0U,
                     1U, &mb, 0U, NULL, 0U, NULL);
}

static void nla_vk_fill_nibble_128(const nla_vec_t *mat, nla_vec_t *tbl) {
  nla_precompute_nibbles_u64(mat, tbl);
  nla_precompute_nibbles_u64(mat + 64U, tbl + 256U);
}

static uint64_t *nla_vk_lanczos_once(const nla_matrix_t *matrix,
                                     nla_vk_ctx_t *ctx,
                                     uint64_t *rng_state,
                                     uint64_t *result_mask,
                                     int verbose,
                                     la_lanczos_stats_t *stats,
                                     int *hw_error) {
  uint32_t ncols = (uint32_t)matrix->ncols;
  size_t vec_bytes = (size_t)ncols * sizeof(nla_vec_t);
  nla_vk_buf_t buf_v[4], buf_x, buf_initial;
  nla_vk_handle_t dpool = NLA_VK_NULL;
  nla_vk_cb_t cb_all[7];
  nla_vk_cb_t cb_init = NULL, cb_iter[4], cb_single[2];
  int cb_alloced = 0;
  nla_vec_t winv_store[3][NLA_VBITS], vt_a_v_store[2][NLA_VBITS];
  nla_vec_t vt_a2_v_store[2][NLA_VBITS], vt_v0_store[4][NLA_VBITS];
  nla_vec_t *winv[3], *vt_a_v[2], *vt_a2_v[2], *vt_v0[3], *vt_v0_next;
  nla_vec_t d[NLA_VBITS], e[NLA_VBITS], f[NLA_VBITS], temporary[NLA_VBITS];
  unsigned int selected[2][NLA_VBITS];
  unsigned int dim0 = 0, dim1 = NLA_VBITS;
  nla_vec_t mask0 = nla_vec_zero(), mask1 = nla_vec_ones();
  unsigned long i, iteration = 0, dimensions_solved = 0;
  unsigned long active_iter_rows = matrix->active_rows - matrix->post_rows;
  unsigned long rank_bound = active_iter_rows < matrix->ncols
                               ? active_iter_rows : matrix->ncols;
  double started = verbose > 1 ? nla_wall_now() : -1.0;
  double next_report = started + NLA_PROGRESS_SECONDS;
  uint32_t rot = 0U;
  int failed = 0;
  nla_vec_t *cpu_table = NULL, *cpu_x = NULL;
  uint64_t *result = NULL;

  memset(buf_v, 0, sizeof(buf_v));
  memset(&buf_x, 0, sizeof(buf_x));
  memset(&buf_initial, 0, sizeof(buf_initial));
  memset(cb_all, 0, sizeof(cb_all));
  memset(cb_iter, 0, sizeof(cb_iter));
  memset(cb_single, 0, sizeof(cb_single));

  *result_mask = 0;
  if (hw_error != NULL)
    *hw_error = 0;
  winv[0] = winv_store[0]; winv[1] = winv_store[1]; winv[2] = winv_store[2];
  vt_a_v[0] = vt_a_v_store[0]; vt_a_v[1] = vt_a_v_store[1];
  vt_a2_v[0] = vt_a2_v_store[0]; vt_a2_v[1] = vt_a2_v_store[1];
  vt_v0[0] = vt_v0_store[0]; vt_v0[1] = vt_v0_store[1];
  vt_v0[2] = vt_v0_store[2]; vt_v0_next = vt_v0_store[3];
  memset(winv_store, 0, sizeof(winv_store));
  memset(vt_a_v_store, 0, sizeof(vt_a_v_store));
  memset(vt_a2_v_store, 0, sizeof(vt_a2_v_store));
  memset(vt_v0_store, 0, sizeof(vt_v0_store));
  for (i = 0; i < (unsigned long)NLA_VBITS; i++)
    selected[1][i] = (unsigned int)i;

  {
    size_t table_slabs = matrix->dense_slabs != 0 ? (size_t)matrix->dense_slabs : 1U;
    if (table_slabs < (size_t)NLA_VWORDS)
      table_slabs = (size_t)NLA_VWORDS;
    cpu_table = (nla_vec_t *)nla_malloc(table_slabs * (8U * 256U),
                                        sizeof(*cpu_table));
  }
  cpu_x = (nla_vec_t *)nla_malloc(ncols, sizeof(*cpu_x));
  for (i = 0; i < ncols; i++)
    cpu_x[i] = nla_vec_rand(rng_state);

  if (!nla_vk_upload(ctx, cpu_x, vec_bytes, &buf_x) ||
      !nla_vk_upload(ctx, NULL, vec_bytes, &buf_v[0]) ||
      !nla_vk_upload(ctx, NULL, vec_bytes, &buf_v[1]) ||
      !nla_vk_upload(ctx, NULL, vec_bytes, &buf_v[2]) ||
      !nla_vk_upload(ctx, NULL, vec_bytes, &buf_v[3]) ||
      !nla_vk_upload(ctx, NULL, vec_bytes, &buf_initial) ||
      !nla_vk_zero(ctx, &buf_v[1]) ||
      !nla_vk_zero(ctx, &buf_v[2])) {
    failed = 1;
    if (hw_error != NULL) *hw_error = 1;
    goto cleanup;
  }

  /* Allocate descriptor pool and pre-record init, 4 cyclic iteration CBs,
   * and 2 single-inner-product CBs for iterations 1 and 2. */
  {
    uint32_t max_sets = 80U + 10U * (ctx->csr_nstripes + ctx->csc_nstripes);
    nla_vk_dp_size_t dps;
    nla_vk_dpool_ci_t dpci;
    nla_vk_cb_alloc_t ca;
    nla_vk_cb_begin_t bi;
    nla_vk_buf_copy_t cp;
    nla_vk_mem_barrier_t mb;
    uint32_t r_idx;

    dps.type = NLA_VK_DESC_STORAGE_BUF;
    dps.descriptorCount = max_sets * NLA_VK_MAX_BIND;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = NLA_VK_STYPE_DPOOL_CI;
    dpci.maxSets = max_sets;
    dpci.poolSizeCount = 1U;
    dpci.pPoolSizes = &dps;
    if (ctx->fn.createDPool(ctx->dev, &dpci, NULL, &dpool) != 0) {
      failed = 1;
      if (hw_error != NULL) *hw_error = 1;
      goto cleanup;
    }

    memset(&ca, 0, sizeof(ca));
    ca.sType = NLA_VK_STYPE_CB_ALLOC;
    ca.commandPool = ctx->cpool;
    ca.level = 0U;
    ca.commandBufferCount = 7U;
    if (ctx->fn.allocCB(ctx->dev, &ca, cb_all) != 0) {
      failed = 1;
      if (hw_error != NULL) *hw_error = 1;
      goto cleanup;
    }
    cb_alloced = 1;
    cb_init = cb_all[0];
    for (r_idx = 0; r_idx < 4U; r_idx++) cb_iter[r_idx] = cb_all[1U + r_idx];
    cb_single[0] = cb_all[5];
    cb_single[1] = cb_all[6];

    /* Record cb_init: v[0] = A*x; initial = v[0]; v[3] = A*v[0]; inner_both; inner_single */
    memset(&bi, 0, sizeof(bi));
    bi.sType = NLA_VK_STYPE_CB_BEGIN;
    bi.flags = NLA_VK_CB_ONE_TIME_BIT;
    if (ctx->fn.beginCB(cb_init, &bi) != 0 ||
        !nla_vk_rec_mul_sym(ctx, cb_init, dpool, buf_x.buf, buf_v[0].buf)) {
      failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
    }
    mb.sType = NLA_VK_STYPE_MEM_BARRIER;
    mb.pNext = NULL;
    mb.srcAccessMask = NLA_VK_ACC_SHADER_W;
    mb.dstAccessMask = NLA_VK_ACC_XFER_R | NLA_VK_ACC_XFER_W | NLA_VK_ACC_SHADER_R;
    ctx->fn.cmdBarrier(cb_init, NLA_VK_PS_COMPUTE,
                       NLA_VK_PS_TRANSFER | NLA_VK_PS_COMPUTE,
                       0U, 1U, &mb, 0U, NULL, 0U, NULL);
    cp.srcOffset = 0; cp.dstOffset = 0; cp.size = (uint64_t)vec_bytes;
    ctx->fn.cmdCopyBuf(cb_init, buf_v[0].buf, buf_initial.buf, 1U, &cp);
    mb.srcAccessMask = NLA_VK_ACC_XFER_W;
    mb.dstAccessMask = NLA_VK_ACC_SHADER_R;
    ctx->fn.cmdBarrier(cb_init, NLA_VK_PS_TRANSFER, NLA_VK_PS_COMPUTE,
                       0U, 1U, &mb, 0U, NULL, 0U, NULL);
    if (!nla_vk_rec_mul_sym(ctx, cb_init, dpool, buf_v[0].buf, buf_v[3].buf) ||
        !nla_vk_rec_inner_both(ctx, cb_init, dpool, buf_v[0].buf, buf_v[3].buf) ||
        !nla_vk_rec_inner_single(ctx, cb_init, dpool, buf_v[0].buf, buf_initial.buf, 256U)) {
      failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
    }
    nla_vk_cmd_host_read_barrier(ctx, cb_init);
    if (ctx->fn.endCB(cb_init) != 0) {
      failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
    }

    /* Record reusable cb_iter[0..3] for the 4 cyclic buffer rotations. */
    memset(&bi, 0, sizeof(bi));
    bi.sType = NLA_VK_STYPE_CB_BEGIN;
    for (r_idx = 0; r_idx < 4U; r_idx++) {
      uint32_t i0 = (4U - r_idx) & 3U;
      uint32_t i1 = (5U - r_idx) & 3U;
      uint32_t i2 = (6U - r_idx) & 3U;
      uint32_t in = (7U - r_idx) & 3U;
      nla_vk_handle_t ub[6], uds;
      if (ctx->fn.beginCB(cb_iter[r_idx], &bi) != 0) {
        failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
      }
      ub[0] = buf_v[i0].buf;
      ub[1] = buf_v[i1].buf;
      ub[2] = buf_v[i2].buf;
      ub[3] = buf_v[in].buf;
      ub[4] = buf_x.buf;
      ub[5] = ctx->buf_update.buf;
      uds = nla_vk_make_ds(ctx, dpool, ub, 6U);
      if (!uds) {
        failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
      }
      ctx->fn.cmdBindPipe(cb_iter[r_idx], NLA_VK_BIND_COMPUTE, ctx->p_vec_update);
      ctx->fn.cmdBindDS(cb_iter[r_idx], NLA_VK_BIND_COMPUTE, ctx->pl, 0U, 1U, &uds, 0U, NULL);
      nla_vk_dispatch_1d(ctx, cb_iter[r_idx], ((ncols - 1U) / 256U) + 1U);
      nla_vk_cmd_compute_barrier(ctx, cb_iter[r_idx]);

      if (!nla_vk_rec_mul_sym(ctx, cb_iter[r_idx], dpool, buf_v[in].buf, buf_v[i2].buf) ||
          !nla_vk_rec_inner_both(ctx, cb_iter[r_idx], dpool, buf_v[in].buf, buf_v[i2].buf)) {
        failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
      }
      nla_vk_cmd_host_read_barrier(ctx, cb_iter[r_idx]);
      if (ctx->fn.endCB(cb_iter[r_idx]) != 0) {
        failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
      }
    }

    /* Record cb_single[0] (iter 1: vnext = buf_v[3]) and cb_single[1] (iter 2: vnext = buf_v[2]). */
    bi.flags = NLA_VK_CB_ONE_TIME_BIT;
    for (r_idx = 0; r_idx < 2U; r_idx++) {
      uint32_t in = (7U - r_idx) & 3U;
      if (ctx->fn.beginCB(cb_single[r_idx], &bi) != 0 ||
          !nla_vk_rec_inner_single(ctx, cb_single[r_idx], dpool,
                                   buf_v[in].buf, buf_initial.buf, 256U)) {
        failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
      }
      nla_vk_cmd_host_read_barrier(ctx, cb_single[r_idx]);
      if (ctx->fn.endCB(cb_single[r_idx]) != 0) {
        failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
      }
    }

    if (!nla_vk_submit_wait(ctx, cb_init)) {
      failed = 1; if (hw_error != NULL) *hw_error = 1; goto cleanup;
    }
  }

  for (;;) {
    const nla_vec_t *inner_res = (const nla_vec_t *)ctx->buf_inner_out.mapped;
    nla_v_update_p_t *up = (nla_v_update_p_t *)ctx->buf_update.mapped;
    nla_vec_t *swap;
    int use_f;

    if (started >= 0.0 && (iteration & 7UL) == 0) {
      double now = nla_wall_now();
      if (now >= next_report) {
        printf("# siqs Lanczos Vulkan %.0f s into attempt, %lu iterations\n",
               now - started, iteration);
        fflush(stdout);
        next_report = now + NLA_PROGRESS_SECONDS;
      }
    }

    iteration++;
    memcpy(vt_a_v[0], inner_res, NLA_VBITS * sizeof(nla_vec_t));
    if (nla_all_zero(vt_a_v[0]))
      break;
    memcpy(vt_a2_v[0], inner_res + NLA_VBITS, NLA_VBITS * sizeof(nla_vec_t));

    dim0 = nla_find_nonsingular(vt_a_v[0], selected[0], selected[1],
                                dim1, winv[0]);
    if (dim0 == 0) {
      failed = 1;
      break;
    }
    mask0 = nla_vec_zero();
    for (i = 0; i < dim0; i++)
      mask0 = nla_vec_set_bit(mask0, selected[0][i]);

    if (rank_bound > (unsigned long)NLA_VBITS &&
        dimensions_solved < rank_bound - (unsigned long)NLA_VBITS &&
        !nla_vec_is_ones(nla_vec_or(mask0, mask1))) {
      failed = 1;
      break;
    }
    dimensions_solved += dim0;

    if (iteration <= 3)
      memcpy(vt_v0[0], inner_res + 2U * NLA_VBITS,
             NLA_VBITS * sizeof(nla_vec_t));

    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      d[i] = nla_vec_xor(vt_a_v[0][i], nla_vec_and(vt_a2_v[0][i], mask0));
    nla_small_multiply(winv[0], d, d, cpu_table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      d[i] = nla_vec_flip_bit(d[i], (unsigned int)i);
    nla_vk_fill_nibble_128(d, up->tbl_D);
    nla_small_transpose(d, temporary);
    nla_small_multiply(temporary, vt_v0[0], vt_v0_next, cpu_table);

    nla_small_multiply(winv[1], vt_a_v[0], e, cpu_table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      e[i] = nla_vec_and(e[i], mask0);
    nla_vk_fill_nibble_128(e, up->tbl_E);
    nla_small_transpose(e, temporary);
    nla_small_multiply(temporary, vt_v0[1], e, cpu_table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      vt_v0_next[i] = nla_vec_xor(vt_v0_next[i], e[i]);

    use_f = !nla_vec_is_ones(mask1);
    if (use_f) {
      nla_small_multiply(vt_a_v[1], winv[1], f, cpu_table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        f[i] = nla_vec_flip_bit(f[i], (unsigned int)i);
      nla_small_multiply(winv[2], f, f, cpu_table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        temporary[i] = nla_vec_and(mask0,
            nla_vec_xor(vt_a_v[1][i], nla_vec_and(vt_a2_v[1][i], mask1)));
      nla_small_multiply(f, temporary, f, cpu_table);
      nla_vk_fill_nibble_128(f, up->tbl_F);
      nla_small_transpose(f, temporary);
      nla_small_multiply(temporary, vt_v0[2], f, cpu_table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        vt_v0_next[i] = nla_vec_xor(vt_v0_next[i], f[i]);
    }

    nla_small_multiply(winv[0], vt_v0[0], d, cpu_table);
    nla_vk_fill_nibble_128(d, up->tbl_DX);

    up->mask0[0] = (uint32_t)(mask0.w[0] & 0xffffffffU);
    up->mask0[1] = (uint32_t)(mask0.w[0] >> 32);
    up->mask0[2] = (uint32_t)(mask0.w[1] & 0xffffffffU);
    up->mask0[3] = (uint32_t)(mask0.w[1] >> 32);
    up->ncols = ncols;
    up->use_f = (uint32_t)use_f;

    if (!nla_vk_submit_wait(ctx, cb_iter[rot]) ||
        (iteration < 3 && !nla_vk_submit_wait(ctx, cb_single[iteration - 1UL]))) {
      failed = 1;
      if (hw_error != NULL) *hw_error = 1;
      break;
    }

    rot = (rot + 1U) & 3U;
    swap = winv[2]; winv[2] = winv[1]; winv[1] = winv[0]; winv[0] = swap;
    swap = vt_v0[2]; vt_v0[2] = vt_v0[1]; vt_v0[1] = vt_v0[0];
    vt_v0[0] = vt_v0_next; vt_v0_next = swap;
    swap = vt_a_v[1]; vt_a_v[1] = vt_a_v[0]; vt_a_v[0] = swap;
    swap = vt_a2_v[1]; vt_a2_v[1] = vt_a2_v[0]; vt_a2_v[0] = swap;
    memcpy(selected[1], selected[0], sizeof(selected[0]));
    dim1 = dim0;
    mask1 = mask0;

    if (iteration > matrix->ncols + (unsigned long)NLA_VBITS) {
      failed = 1;
      break;
    }
  }

  if (stats != NULL) {
    stats->iterations += (uint64_t)iteration;
    ++stats->attempts;
  }
  if (verbose > 2) {
    printf("# siqs Lanczos Vulkan attempt %s after %lu iterations (dimension %lu)\n",
           failed ? "failed" : "completed", iteration, dimensions_solved);
    fflush(stdout);
  }

  if (!failed) {
    uint32_t cur_v0 = (4U - rot) & 3U;
    nla_vec_t *cpu_v0 = (nla_vec_t *)nla_malloc(ncols, sizeof(*cpu_v0));
    nla_vec_t *bx = (nla_vec_t *)nla_calloc((size_t)matrix->image_rows,
                                            sizeof(*bx));
    nla_vec_t *bv = (nla_vec_t *)nla_calloc((size_t)matrix->image_rows,
                                            sizeof(*bv));
    nla_vec_t post_x[64], post_v[64];
    unsigned int dependencies;
    uint64_t actual_mask = 0;

    if (nla_vk_download(ctx, &buf_x, cpu_x, vec_bytes) &&
        nla_vk_download(ctx, &buf_v[cur_v0], cpu_v0, vec_bytes)) {
      nla_matrix_mul(matrix, cpu_x, bx, cpu_table);
      nla_matrix_mul(matrix, cpu_v0, bv, cpu_table);
      if (matrix->post_rows != 0) {
        nla_u64_inner_product(matrix->post_bits, cpu_x, post_x,
                              matrix->ncols, cpu_table);
        nla_u64_inner_product(matrix->post_bits, cpu_v0, post_v,
                              matrix->ncols, cpu_table);
        memcpy(bx + matrix->iteration_rows, post_x,
               matrix->post_rows * sizeof(*post_x));
        memcpy(bv + matrix->iteration_rows, post_v,
               matrix->post_rows * sizeof(*post_v));
      }
      result = (uint64_t *)nla_malloc(ncols, sizeof(*result));
      dependencies = nla_combine_candidates(matrix->ncols, matrix->image_rows,
                                            cpu_x, cpu_v0, bx, bv, result);
      if (dependencies == 0) {
        free(result);
        result = NULL;
      } else {
        for (i = 0; i < ncols; i++)
          actual_mask |= result[i];
        if (actual_mask == 0) {
          free(result);
          result = NULL;
        } else if (!nla_verify_input_matrix(matrix, result)) {
          croak("lanczos-vulkan: computed dependencies failed verification");
        } else {
          *result_mask = actual_mask;
        }
      }
    } else if (hw_error != NULL) {
      *hw_error = 1;
    }
    free(bv);
    free(bx);
    free(cpu_v0);
  }

cleanup:
  if (ctx->dev != NULL)
    ctx->fn.devWaitIdle(ctx->dev);
  if (cb_alloced)
    ctx->fn.freeCB(ctx->dev, ctx->cpool, 7U, cb_all);
  if (dpool != NLA_VK_NULL)
    ctx->fn.destroyDPool(ctx->dev, dpool, NULL);
  nla_vk_buf_destroy(ctx, &buf_initial);
  nla_vk_buf_destroy(ctx, &buf_v[3]);
  nla_vk_buf_destroy(ctx, &buf_v[2]);
  nla_vk_buf_destroy(ctx, &buf_v[1]);
  nla_vk_buf_destroy(ctx, &buf_v[0]);
  nla_vk_buf_destroy(ctx, &buf_x);
  free(cpu_x);
  free(cpu_table);
  return result;
}

static int nla_vk_want_auto(unsigned long ncols, uint32_t nthreads) {
  const char *env_no = getenv("SIQS_LANCZOS_NO_VULKAN");
  const char *env_nogpu = getenv("SIQS_LANCZOS_NO_GPU");
  const char *env_vk = getenv("SIQS_LANCZOS_VULKAN");
  const char *env_gpu = getenv("SIQS_LANCZOS_GPU");
  const char *sel = (env_vk != NULL && env_vk[0] != '\0') ? env_vk : env_gpu;
  (void)nthreads;
  if ((env_no != NULL && env_no[0] != '\0' && strcmp(env_no, "0") != 0) ||
      (env_nogpu != NULL && env_nogpu[0] != '\0' && strcmp(env_nogpu, "0") != 0))
    return 0;
  if (sel == NULL || sel[0] == '\0' || strcmp(sel, "0") == 0)
    return 0;
  if (strcmp(sel, "force") == 0 || strcmp(sel, "all") == 0)
    return 1;
  return ncols >= (unsigned long)NLA_VULKAN_MIN_COLS;
}

#endif /* NLA_USE_VULKAN */
