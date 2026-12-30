/*
 * Pure-C Metal GPU block-Lanczos backend for lanczos.c (macOS arm64, VBITS=128).
 * This is not a separate compilation unit.  It loads Metal.framework,
 * Foundation.framework, and libobjc.A.dylib at runtime via dlopen/dlsym with
 * zero Objective-C, Swift, Xcode, or -framework linker dependencies, embeds
 * its MSL kernels as C strings, and falls back silently to the CPU solver if
 * no Metal GPU is available or any GPU operation fails.
 *
 * Copyright (c) 2026 Dana Jacobsen.  See LICENSE for redistribution terms.
 */

#if NLA_USE_METAL

#include <dlfcn.h>

#define NLA_METAL_MAX_STRIPES 64U
#define NLA_METAL_CSR_COLS    (512U * 1024U)
#define NLA_METAL_CSC_ROWS    (512U * 1024U)
#define NLA_MTL_STORAGE_SHARED  (0UL << 4)
#define NLA_MTL_STORAGE_PRIVATE (2UL << 4)
#define NLA_MTL_CB_COMPLETED    UINT64_C(4)
#define NLA_MTL_DISPATCH_CONCURRENT 1UL
#define NLA_MTL_BARRIER_BUFFERS     1UL

typedef void *nla_objc_id;
typedef void *nla_objc_sel;

typedef struct {
  size_t width;
  size_t height;
  size_t depth;
} nla_mtl_size_t;

typedef struct {
  size_t location;
  size_t length;
} nla_ns_range_t;

typedef struct {
  nla_objc_id (*getClass)(const char *name);
  nla_objc_sel (*selReg)(const char *name);
  void *msgSend;
  void *(*poolPush)(void);
  void (*poolPop)(void *pool);
  nla_objc_id (*createDevice)(void);

  nla_objc_sel s_release;
  nla_objc_sel s_alloc;
  nla_objc_sel s_init;
  nla_objc_sel s_name;
  nla_objc_sel s_UTF8String;
  nla_objc_sel s_stringWithUTF8String;
  nla_objc_sel s_localizedDescription;
  nla_objc_sel s_hasUnifiedMemory;
  nla_objc_sel s_recommendedMaxWorkingSetSize;
  nla_objc_sel s_newCommandQueue;
  nla_objc_sel s_newLibraryWithSource;
  nla_objc_sel s_newFunctionWithName;
  nla_objc_sel s_newComputePipelineState;
  nla_objc_sel s_maxTotalThreadsPerThreadgroup;
  nla_objc_sel s_threadExecutionWidth;
  nla_objc_sel s_newBufferWithLength;
  nla_objc_sel s_newBufferWithBytes;
  nla_objc_sel s_contents;
  nla_objc_sel s_commandBuffer;
  nla_objc_sel s_computeCommandEncoderWithDispatchType;
  nla_objc_sel s_memoryBarrierWithScope;
  nla_objc_sel s_blitCommandEncoder;
  nla_objc_sel s_endEncoding;
  nla_objc_sel s_commit;
  nla_objc_sel s_waitUntilCompleted;
  nla_objc_sel s_status;
  nla_objc_sel s_setComputePipelineState;
  nla_objc_sel s_setBuffer;
  nla_objc_sel s_setBytes;
  nla_objc_sel s_dispatchThreadgroups;
  nla_objc_sel s_copyFromBuffer;
  nla_objc_sel s_fillBuffer;
} nla_metal_rt_t;

static int nla_metal_sym(void *handle, const char *name, void *dst_fn_ptr) {
  void *sym = dlsym(handle, name);
  if (sym == NULL)
    return 0;
  memcpy(dst_fn_ptr, &sym, sizeof(sym));
  return 1;
}

static nla_objc_id nla_m0(const nla_metal_rt_t *rt, nla_objc_id obj,
                          nla_objc_sel sel) {
  nla_objc_id (*fn)(nla_objc_id, nla_objc_sel);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(obj, sel);
}

static void nla_mv0(const nla_metal_rt_t *rt, nla_objc_id obj,
                    nla_objc_sel sel) {
  void (*fn)(nla_objc_id, nla_objc_sel);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(obj, sel);
}

static uint64_t nla_mu64(const nla_metal_rt_t *rt, nla_objc_id obj,
                         nla_objc_sel sel) {
  uint64_t (*fn)(nla_objc_id, nla_objc_sel);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(obj, sel);
}

static int nla_mbool(const nla_metal_rt_t *rt, nla_objc_id obj,
                     nla_objc_sel sel) {
  signed char (*fn)(nla_objc_id, nla_objc_sel);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return (int)fn(obj, sel);
}

static const char *nla_mcstr(const nla_metal_rt_t *rt, nla_objc_id nsstr) {
  const char *(*fn)(nla_objc_id, nla_objc_sel);
  if (nsstr == NULL)
    return "";
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(nsstr, rt->s_UTF8String);
}

static nla_objc_id nla_nsstr(const nla_metal_rt_t *rt, const char *s) {
  nla_objc_id (*fn)(nla_objc_id, nla_objc_sel, const char *);
  nla_objc_id cls = rt->getClass("NSString");
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(cls, rt->s_stringWithUTF8String, s);
}

static nla_objc_id nla_m_buf_len(const nla_metal_rt_t *rt, nla_objc_id dev,
                                 size_t len, unsigned long opts) {
  nla_objc_id (*fn)(nla_objc_id, nla_objc_sel, size_t, unsigned long);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(dev, rt->s_newBufferWithLength, len, opts);
}

static nla_objc_id nla_m_buf_bytes(const nla_metal_rt_t *rt, nla_objc_id dev,
                                   const void *ptr, size_t len,
                                   unsigned long opts) {
  nla_objc_id (*fn)(nla_objc_id, nla_objc_sel, const void *, size_t,
                    unsigned long);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(dev, rt->s_newBufferWithBytes, ptr, len, opts);
}

static void *nla_m_contents(const nla_metal_rt_t *rt, nla_objc_id buf) {
  void *(*fn)(nla_objc_id, nla_objc_sel);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(buf, rt->s_contents);
}

static void nla_m_set_pso(const nla_metal_rt_t *rt, nla_objc_id enc,
                          nla_objc_id pso) {
  void (*fn)(nla_objc_id, nla_objc_sel, nla_objc_id);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(enc, rt->s_setComputePipelineState, pso);
}

static void nla_m_set_buf(const nla_metal_rt_t *rt, nla_objc_id enc,
                          nla_objc_id buf, size_t off, size_t idx) {
  void (*fn)(nla_objc_id, nla_objc_sel, nla_objc_id, size_t, size_t);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(enc, rt->s_setBuffer, buf, off, idx);
}

static void nla_m_set_bytes(const nla_metal_rt_t *rt, nla_objc_id enc,
                            const void *ptr, size_t len, size_t idx) {
  void (*fn)(nla_objc_id, nla_objc_sel, const void *, size_t, size_t);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(enc, rt->s_setBytes, ptr, len, idx);
}

static void nla_m_dispatch(const nla_metal_rt_t *rt, nla_objc_id enc,
                           size_t gx, size_t gy, size_t gz,
                           size_t tx, size_t ty, size_t tz) {
  void (*fn)(nla_objc_id, nla_objc_sel, nla_mtl_size_t, nla_mtl_size_t);
  nla_mtl_size_t g, t;
  g.width = gx; g.height = gy; g.depth = gz;
  t.width = tx; t.height = ty; t.depth = tz;
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(enc, rt->s_dispatchThreadgroups, g, t);
}

static void nla_m_blit_copy(const nla_metal_rt_t *rt, nla_objc_id blit,
                            nla_objc_id src, size_t soff,
                            nla_objc_id dst, size_t doff, size_t size) {
  void (*fn)(nla_objc_id, nla_objc_sel, nla_objc_id, size_t, nla_objc_id,
             size_t, size_t);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(blit, rt->s_copyFromBuffer, src, soff, dst, doff, size);
}

static void nla_m_blit_fill(const nla_metal_rt_t *rt, nla_objc_id blit,
                            nla_objc_id buf, size_t loc, size_t len,
                            uint8_t val) {
  void (*fn)(nla_objc_id, nla_objc_sel, nla_objc_id, nla_ns_range_t, uint8_t);
  nla_ns_range_t r;
  r.location = loc; r.length = len;
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(blit, rt->s_fillBuffer, buf, r, val);
}

static nla_objc_id nla_m_compute_enc(const nla_metal_rt_t *rt, nla_objc_id cb) {
  nla_objc_id (*fn)(nla_objc_id, nla_objc_sel, unsigned long);
  if (cb == NULL)
    return NULL;
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  return fn(cb, rt->s_computeCommandEncoderWithDispatchType,
            NLA_MTL_DISPATCH_CONCURRENT);
}

static void nla_m_barrier(const nla_metal_rt_t *rt, nla_objc_id enc) {
  void (*fn)(nla_objc_id, nla_objc_sel, unsigned long);
  memcpy(&fn, &rt->msgSend, sizeof(fn));
  fn(enc, rt->s_memoryBarrierWithScope, NLA_MTL_BARRIER_BUFFERS);
}

static int nla_metal_commit_wait(const nla_metal_rt_t *rt, nla_objc_id cb) {
  nla_mv0(rt, cb, rt->s_commit);
  nla_mv0(rt, cb, rt->s_waitUntilCompleted);
  return nla_mu64(rt, cb, rt->s_status) == NLA_MTL_CB_COMPLETED;
}

static int nla_metal_rt_init(nla_metal_rt_t *rt) {
  void *h_objc, *h_found, *h_metal;
  memset(rt, 0, sizeof(*rt));
  h_objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY);
  h_found = dlopen("/System/Library/Frameworks/Foundation.framework/Foundation",
                   RTLD_LAZY);
  h_metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal",
                   RTLD_LAZY);
  if (h_objc == NULL || h_found == NULL || h_metal == NULL)
    return 0;
  rt->msgSend = dlsym(h_objc, "objc_msgSend");
  if (rt->msgSend == NULL ||
      !nla_metal_sym(h_objc, "objc_getClass", &rt->getClass) ||
      !nla_metal_sym(h_objc, "sel_registerName", &rt->selReg) ||
      !nla_metal_sym(h_objc, "objc_autoreleasePoolPush", &rt->poolPush) ||
      !nla_metal_sym(h_objc, "objc_autoreleasePoolPop", &rt->poolPop) ||
      !nla_metal_sym(h_metal, "MTLCreateSystemDefaultDevice", &rt->createDevice))
    return 0;

  rt->s_release = rt->selReg("release");
  rt->s_alloc = rt->selReg("alloc");
  rt->s_init = rt->selReg("init");
  rt->s_name = rt->selReg("name");
  rt->s_UTF8String = rt->selReg("UTF8String");
  rt->s_stringWithUTF8String = rt->selReg("stringWithUTF8String:");
  rt->s_localizedDescription = rt->selReg("localizedDescription");
  rt->s_hasUnifiedMemory = rt->selReg("hasUnifiedMemory");
  rt->s_recommendedMaxWorkingSetSize = rt->selReg("recommendedMaxWorkingSetSize");
  rt->s_newCommandQueue = rt->selReg("newCommandQueue");
  rt->s_newLibraryWithSource = rt->selReg("newLibraryWithSource:options:error:");
  rt->s_newFunctionWithName = rt->selReg("newFunctionWithName:");
  rt->s_newComputePipelineState =
      rt->selReg("newComputePipelineStateWithFunction:error:");
  rt->s_maxTotalThreadsPerThreadgroup =
      rt->selReg("maxTotalThreadsPerThreadgroup");
  rt->s_threadExecutionWidth = rt->selReg("threadExecutionWidth");
  rt->s_newBufferWithLength = rt->selReg("newBufferWithLength:options:");
  rt->s_newBufferWithBytes = rt->selReg("newBufferWithBytes:length:options:");
  rt->s_contents = rt->selReg("contents");
  rt->s_commandBuffer = rt->selReg("commandBuffer");
  rt->s_computeCommandEncoderWithDispatchType =
      rt->selReg("computeCommandEncoderWithDispatchType:");
  rt->s_memoryBarrierWithScope = rt->selReg("memoryBarrierWithScope:");
  rt->s_blitCommandEncoder = rt->selReg("blitCommandEncoder");
  rt->s_endEncoding = rt->selReg("endEncoding");
  rt->s_commit = rt->selReg("commit");
  rt->s_waitUntilCompleted = rt->selReg("waitUntilCompleted");
  rt->s_status = rt->selReg("status");
  rt->s_setComputePipelineState = rt->selReg("setComputePipelineState:");
  rt->s_setBuffer = rt->selReg("setBuffer:offset:atIndex:");
  rt->s_setBytes = rt->selReg("setBytes:length:atIndex:");
  rt->s_dispatchThreadgroups =
      rt->selReg("dispatchThreadgroups:threadsPerThreadgroup:");
  rt->s_copyFromBuffer =
      rt->selReg("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:");
  rt->s_fillBuffer = rt->selReg("fillBuffer:range:value:");
  return 1;
}

/* Embedded MSL kernel source (<= 509-byte literals for strict C89). */
static const char * const nla_metal_msl_chunks[] = {
  "#include <metal_stdlib>\n"
  "using namespace metal;\n"
  "inline uint4 simd_xor_u4_2(uint4 v) {\n"
  "  v.x^=simd_shuffle_xor(v.x,1); v.y^=simd_shuffle_xor(v.y,1);\n"
  "  v.z^=simd_shuffle_xor(v.z,1); v.w^=simd_shuffle_xor(v.w,1);\n"
  "  return v;\n}\n"
  "inline uint4 simd_xor_u4_4(uint4 v) {\n"
  "  v.x^=simd_shuffle_xor(v.x,2); v.y^=simd_shuffle_xor(v.y,2);\n"
  "  v.z^=simd_shuffle_xor(v.z,2); v.w^=simd_shuffle_xor(v.w,2);\n"
  "  return simd_xor_u4_2(v);\n}\n",

  "inline uint4 simd_xor_u4_8(uint4 v) {\n"
  "  v.x^=simd_shuffle_xor(v.x,4); v.y^=simd_shuffle_xor(v.y,4);\n"
  "  v.z^=simd_shuffle_xor(v.z,4); v.w^=simd_shuffle_xor(v.w,4);\n"
  "  return simd_xor_u4_4(v);\n}\n"
  "inline uint4 simd_xor_u4_16(uint4 v) {\n"
  "  v.x^=simd_shuffle_xor(v.x,8); v.y^=simd_shuffle_xor(v.y,8);\n"
  "  v.z^=simd_shuffle_xor(v.z,8); v.w^=simd_shuffle_xor(v.w,8);\n"
  "  return simd_xor_u4_8(v);\n}\n",

  "inline uint4 simd_xor_u4_32(uint4 v) {\n"
  "  v.x^=simd_shuffle_xor(v.x,16); v.y^=simd_shuffle_xor(v.y,16);\n"
  "  v.z^=simd_shuffle_xor(v.z,16); v.w^=simd_shuffle_xor(v.w,16);\n"
  "  return simd_xor_u4_16(v);\n}\n",

  "inline uint4 apply_nibble_64_tg(uint2 bits, threadgroup const uint4 *t) {\n"
  "  uint lo=bits.x, hi=bits.y;\n"
  "  uint4 a=t[0u*16u+(lo&15u)]^t[1u*16u+((lo>>4)&15u)]"
  "^t[2u*16u+((lo>>8)&15u)]^t[3u*16u+((lo>>12)&15u)]"
  "^t[4u*16u+((lo>>16)&15u)]^t[5u*16u+((lo>>20)&15u)]"
  "^t[6u*16u+((lo>>24)&15u)]^t[7u*16u+(lo>>28)];\n",
  "  uint4 b=t[8u*16u+(hi&15u)]^t[9u*16u+((hi>>4)&15u)]"
  "^t[10u*16u+((hi>>8)&15u)]^t[11u*16u+((hi>>12)&15u)]"
  "^t[12u*16u+((hi>>16)&15u)]^t[13u*16u+((hi>>20)&15u)]"
  "^t[14u*16u+((hi>>24)&15u)]^t[15u*16u+(hi>>28)];\n"
  "  return a^b;\n}\n",

  "inline uint4 apply_nibble_128_dev(uint4 v, device const uint4 *t) {\n"
  "  uint4 a=t[0u*16u+(v.x&15u)]^t[1u*16u+((v.x>>4)&15u)]"
  "^t[2u*16u+((v.x>>8)&15u)]^t[3u*16u+((v.x>>12)&15u)]"
  "^t[4u*16u+((v.x>>16)&15u)]^t[5u*16u+((v.x>>20)&15u)]"
  "^t[6u*16u+((v.x>>24)&15u)]^t[7u*16u+(v.x>>28)];\n"
  "  uint4 b=t[8u*16u+(v.y&15u)]^t[9u*16u+((v.y>>4)&15u)]"
  "^t[10u*16u+((v.y>>8)&15u)]^t[11u*16u+((v.y>>12)&15u)]"
  "^t[12u*16u+((v.y>>16)&15u)]^t[13u*16u+((v.y>>20)&15u)]"
  "^t[14u*16u+((v.y>>24)&15u)]^t[15u*16u+(v.y>>28)];\n",

  "  uint4 c=t[16u*16u+(v.z&15u)]^t[17u*16u+((v.z>>4)&15u)]"
  "^t[18u*16u+((v.z>>8)&15u)]^t[19u*16u+((v.z>>12)&15u)]"
  "^t[20u*16u+((v.z>>16)&15u)]^t[21u*16u+((v.z>>20)&15u)]"
  "^t[22u*16u+((v.z>>24)&15u)]^t[23u*16u+(v.z>>28)];\n"
  "  uint4 d=t[24u*16u+(v.w&15u)]^t[25u*16u+((v.w>>4)&15u)]"
  "^t[26u*16u+((v.w>>8)&15u)]^t[27u*16u+((v.w>>12)&15u)]"
  "^t[28u*16u+((v.w>>16)&15u)]^t[29u*16u+((v.w>>20)&15u)]"
  "^t[30u*16u+((v.w>>24)&15u)]^t[31u*16u+(v.w>>28)];\n"
  "  return (a^b)^(c^d);\n}\n",

  "struct DenseParams { uint ncols; uint dense_slabs; uint num_groups; uint pad; };\n"
  "kernel void dense_fwd_partial(device const uint2 *dense_bits [[buffer(0)]],\n"
  "  device const uint4 *v_in [[buffer(1)]], device uint4 *partials [[buffer(2)]],\n"
  "  constant DenseParams &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],\n"
  "  uint lid [[thread_index_in_threadgroup]]) {\n"
  "  uint g=tgid.x, s0=tgid.y*4u, ncols=p.ncols, ng=p.num_groups;\n"
  "  uint nsl=(p.dense_slabs>s0)?min(4u,p.dense_slabs-s0):0u;\n",

  "  if (nsl==0u) return;\n"
  "  uint c0=(uint)(((ulong)ncols*g)/ng), c1=(uint)(((ulong)ncols*(g+1u))/ng);\n"
  "  threadgroup uint tlo[4][64], thi[4][64];\n"
  "  threadgroup uint4 tv[64], comb[16][16];\n"
  "  uint hi=lid>>5, sh=lid&31u;\n"
  "  uint4 a0=uint4(0), a1=uint4(0), a2=uint4(0), a3=uint4(0);\n"
  "  for (uint base=c0; base<c1; base+=64u) {\n"
  "    uint tile=min(64u,c1-base);\n"
  "    tv[lid]=(lid<tile)?v_in[base+lid]:uint4(0);\n",

  "    for (uint j=0u; j<nsl; j++) {\n"
  "      uint2 b=(lid<tile)?dense_bits[(ulong)(s0+j)*ncols+base+lid]:uint2(0);\n"
  "      tlo[j][lid]=b.x; thi[j][lid]=b.y;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    { uint m=lid&15u, gb=lid>>4;\n"
  "      for (uint q=0u; q<4u; q++) {\n"
  "        uint gg=q*4u+gb, k0=gg*4u;\n"
  "        comb[gg][m]=(tv[k0]&(-(m&1u)))^(tv[k0+1u]&(-((m>>1)&1u)))\n"
  "                  ^(tv[k0+2u]&(-((m>>2)&1u)))^(tv[k0+3u]&(-((m>>3)&1u)));\n"
  "      } }\n",

  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint j=0u; j<nsl; j++) {\n"
  "      threadgroup const uint *tb=hi?thi[j]:tlo[j];\n"
  "      uint4 aj=uint4(0);\n"
  "      for (uint gg=0u; gg<16u; gg++) {\n"
  "        uint k0=gg*4u;\n"
  "        uint m=((tb[k0]>>sh)&1u)|(((tb[k0+1u]>>sh)&1u)<<1)\n"
  "             |(((tb[k0+2u]>>sh)&1u)<<2)|(((tb[k0+3u]>>sh)&1u)<<3);\n"
  "        aj^=comb[gg][m];\n"
  "      }\n",

  "      if (j==0u) a0^=aj; else if (j==1u) a1^=aj;\n"
  "      else if (j==2u) a2^=aj; else a3^=aj;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "  }\n"
  "  partials[((ulong)(s0+0u)*ng+g)*64u+lid]=a0;\n"
  "  if (nsl>1u) partials[((ulong)(s0+1u)*ng+g)*64u+lid]=a1;\n"
  "  if (nsl>2u) partials[((ulong)(s0+2u)*ng+g)*64u+lid]=a2;\n"
  "  if (nsl>3u) partials[((ulong)(s0+3u)*ng+g)*64u+lid]=a3;\n}\n",

  "kernel void dense_fwd_reduce_tbl(device const uint4 *partials [[buffer(0)]],\n"
  "  device uint4 *dense_tbl [[buffer(1)]], constant DenseParams &p [[buffer(2)]],\n"
  "  uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {\n"
  "  uint slab=tgid, ng=p.num_groups; threadgroup uint4 dp[64];\n"
  "  if (lid<64u) { uint4 a=uint4(0); ulong b=(ulong)slab*ng*64u+lid;\n"
  "    for (uint g=0; g<ng; g++) a^=partials[b+(ulong)g*64u]; dp[lid]=a; }\n"
  "  threadgroup_barrier(mem_flags::mem_threadgroup);\n",

  "  uint nib=lid>>4, val=lid&15u; uint4 t=uint4(0);\n"
  "  if (val&1u) t^=dp[nib*4u+0u]; if (val&2u) t^=dp[nib*4u+1u];\n"
  "  if (val&4u) t^=dp[nib*4u+2u]; if (val&8u) t^=dp[nib*4u+3u];\n"
  "  dense_tbl[(ulong)slab*256u+lid]=t;\n}\n"
  "struct BandParams { uint row_begin; uint row_count; uint add_mode; uint pad; };\n"
  "kernel void csr_spmv_tg(device const uint *csr_off [[buffer(0)]],\n"
  "  device const uint *csr_cols [[buffer(1)]], device const uint4 *v_in [[buffer(2)]],\n",

  "  device uint4 *w_out [[buffer(3)]], constant BandParams &bp [[buffer(4)]],\n"
  "  uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
  "  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
  "  if (tgid>=bp.row_count) return;\n",
  "  uint row=bp.row_begin+tgid, s=csr_off[row], e=csr_off[row+1u];\n"
  "  if (s==e) { if (bp.add_mode==0u && lid==0u) w_out[row]=uint4(0); return; }\n"
  "  uint4 acc=uint4(0);\n"
  "  for (uint i=s+lid; i<e; i+=256u) acc^=v_in[csr_cols[i]];\n",

  "  acc=simd_xor_u4_32(acc); threadgroup uint4 sa[8];\n"
  "  if (lane==0u) sa[sg]=acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "  if (sg==0u) { uint4 v=simd_xor_u4_8((lane<8u)?sa[lane]:uint4(0));\n"
  "    if (lane==0u) { if (bp.add_mode!=0u) w_out[row]^=v; else w_out[row]=v; } }\n}\n"
  "kernel void csr_spmv_simd32(device const uint *csr_off [[buffer(0)]],\n"
  "  device const uint *csr_cols [[buffer(1)]], device const uint4 *v_in [[buffer(2)]],\n"
  "  device uint4 *w_out [[buffer(3)]], constant BandParams &bp [[buffer(4)]],\n",

  "  uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {\n"
  "  uint lr=gid>>5; if (lr>=bp.row_count) return;\n"
  "  uint row=bp.row_begin+lr, s=csr_off[row], e=csr_off[row+1u];\n"
  "  if (s==e) { if (bp.add_mode==0u && lane==0u) w_out[row]=uint4(0); return; }\n"
  "  uint4 acc=uint4(0); for (uint i=s+lane; i<e; i+=32u) acc^=v_in[csr_cols[i]];\n"
  "  acc=simd_xor_u4_32(acc);\n"
  "  if (lane==0u) { if (bp.add_mode!=0u) w_out[row]^=acc; else w_out[row]=acc; }\n}\n",

  "kernel void csr_spmv_simd16(device const uint *csr_off [[buffer(0)]],\n"
  "  device const uint *csr_cols [[buffer(1)]], device const uint4 *v_in [[buffer(2)]],\n"
  "  device uint4 *w_out [[buffer(3)]], constant BandParams &bp [[buffer(4)]],\n"
  "  uint gid [[thread_position_in_grid]]) {\n"
  "  uint lr=gid>>4; if (lr>=bp.row_count) return;\n"
  "  uint sub=gid&15u, row=bp.row_begin+lr, s=csr_off[row], e=csr_off[row+1u];\n"
  "  if (s==e) { if (bp.add_mode==0u && sub==0u) w_out[row]=uint4(0); return; }\n",

  "  uint4 acc=uint4(0); for (uint i=s+sub; i<e; i+=16u) acc^=v_in[csr_cols[i]];\n"
  "  acc=simd_xor_u4_16(acc);\n"
  "  if (sub==0u) { if (bp.add_mode!=0u) w_out[row]^=acc; else w_out[row]=acc; }\n}\n"
  "kernel void csr_spmv_simd2(device const uint *csr_off [[buffer(0)]],\n"
  "  device const uint *csr_cols [[buffer(1)]], device const uint4 *v_in [[buffer(2)]],\n"
  "  device uint4 *w_out [[buffer(3)]], constant BandParams &bp [[buffer(4)]],\n"
  "  uint gid [[thread_position_in_grid]]) {\n"
  "  uint lr=gid>>1; if (lr>=bp.row_count) return;\n",

  "  uint sub=gid&1u, row=bp.row_begin+lr, s=csr_off[row], e=csr_off[row+1u];\n"
  "  if (s==e) { if (bp.add_mode==0u && sub==0u) w_out[row]=uint4(0); return; }\n"
  "  uint4 acc=uint4(0); for (uint i=s+sub; i<e; i+=2u) acc^=v_in[csr_cols[i]];\n"
  "  acc=simd_xor_u4_2(acc);\n"
  "  if (sub==0u) { if (bp.add_mode!=0u) w_out[row]^=acc; else w_out[row]=acc; }\n}\n"
  "struct CscParams { uint ncols; uint dense_slabs; uint add_mode; uint has_u16; };\n",

  "kernel void csc_u16_s8(device const uint *u16_off [[buffer(0)]],\n"
  "  device const ushort *u16_rows [[buffer(1)]], device const uint4 *w_in [[buffer(2)]],\n"
  "  device const uint2 *dense_bits [[buffer(3)]], device const uint4 *dense_tbl [[buffer(4)]],\n"
  "  device uint4 *v_out [[buffer(5)]], constant CscParams &cp [[buffer(6)]],\n"
  "  uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {\n",

  "  threadgroup uint4 tg_tbl[256];\n"
  "  if (cp.dense_slabs>0u) {\n"
  "    tg_tbl[lid]=dense_tbl[lid]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
  "  uint col=gid>>3; if (col>=cp.ncols) return;\n"
  "  uint sub=gid&7u, s16=u16_off[col], e16=u16_off[col+1u]; uint4 acc=uint4(0);\n"
  "  for (uint i=s16+sub; i<e16; i+=8u) acc^=w_in[(uint)u16_rows[i]];\n",

  "  acc=simd_xor_u4_8(acc);\n"
  "  if (sub==0u) {\n"
  "    if (cp.dense_slabs>0u) acc^=apply_nibble_64_tg(dense_bits[col],tg_tbl);\n"
  "    v_out[col]=acc; }\n}\n"
  "kernel void csc_u32_s4(device const uint *u32_off [[buffer(0)]],\n"
  "  device const uint *u32_rows [[buffer(1)]], device const uint4 *w_in [[buffer(2)]],\n",

  "  device uint4 *v_out [[buffer(3)]], constant CscParams &cp [[buffer(4)]],\n"
  "  uint gid [[thread_position_in_grid]]) {\n"
  "  uint col=gid>>2; if (col>=cp.ncols) return;\n"
  "  uint sub=gid&3u, s32=u32_off[col], e32=u32_off[col+1u];\n"
  "  if (s32==e32) return;\n"
  "  uint4 acc=uint4(0); for (uint i=s32+sub; i<e32; i+=4u) acc^=w_in[u32_rows[i]];\n"
  "  acc=simd_xor_u4_4(acc); if (sub==0u) v_out[col]^=acc;\n}\n",

  "kernel void dense_trans_extra(device const uint2 *dense_bits [[buffer(0)]],\n"
  "  device const uint4 *dense_tbl [[buffer(1)]], device uint4 *v_out [[buffer(2)]],\n"
  "  constant CscParams &cp [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
  "  uint lid [[thread_index_in_threadgroup]]) {\n"
  "  threadgroup uint4 tg_tbl[256];\n"
  "  uint ncols=cp.ncols, base=tgid*1024u+lid;\n"
  "  uint c0=base, c1=base+256u, c2=base+512u, c3=base+768u;\n",

  "  uint4 a0=(c0<ncols)?v_out[c0]:uint4(0), a1=(c1<ncols)?v_out[c1]:uint4(0);\n"
  "  uint4 a2=(c2<ncols)?v_out[c2]:uint4(0), a3=(c3<ncols)?v_out[c3]:uint4(0);\n"
  "  for (uint s=1u; s<cp.dense_slabs; s++) {\n"
  "    tg_tbl[lid]=dense_tbl[(ulong)s*256u+lid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    ulong sb=(ulong)s*ncols;\n",

  "    if (c0<ncols) a0^=apply_nibble_64_tg(dense_bits[sb+c0],tg_tbl);\n"
  "    if (c1<ncols) a1^=apply_nibble_64_tg(dense_bits[sb+c1],tg_tbl);\n"
  "    if (c2<ncols) a2^=apply_nibble_64_tg(dense_bits[sb+c2],tg_tbl);\n"
  "    if (c3<ncols) a3^=apply_nibble_64_tg(dense_bits[sb+c3],tg_tbl);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n"
  "  if (c0<ncols) v_out[c0]=a0; if (c1<ncols) v_out[c1]=a1;\n"
  "  if (c2<ncols) v_out[c2]=a2; if (c3<ncols) v_out[c3]=a3;\n}\n",

  "struct InnerParams { uint ncols; uint num_groups; };\n"
  "kernel void inner_both_partial(device const uint4 *a_in [[buffer(0)]],\n"
  "  device const uint4 *b_in [[buffer(1)]], device uint4 *part_ab [[buffer(2)]],\n"
  "  device uint4 *part_bb [[buffer(3)]], constant InnerParams &ip [[buffer(4)]],\n"
  "  uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {\n"
  "  uint c0=(uint)(((ulong)ip.ncols*tgid)/ip.num_groups);\n"
  "  uint c1=(uint)(((ulong)ip.ncols*(tgid+1u))/ip.num_groups);\n",

  "  threadgroup uint aw[4][64], bw[4][64];\n"
  "  threadgroup uint4 tb[64], comb[16][16];\n"
  "  uint word=lid>>5, sh=lid&31u, c=lid&63u; uint4 ab=uint4(0), bb=uint4(0);\n"
  "  for (uint base=c0; base<c1; base+=64u) {\n"
  "    uint tile=min(64u,c1-base);\n"
  "    if (lid<64u) {\n"
  "      uint4 a=(c<tile)?a_in[base+c]:uint4(0);\n"
  "      aw[0][c]=a.x; aw[1][c]=a.y; aw[2][c]=a.z; aw[3][c]=a.w;\n"
  "    } else {\n"
  "      uint4 b=(c<tile)?b_in[base+c]:uint4(0);\n",

  "      bw[0][c]=b.x; bw[1][c]=b.y; bw[2][c]=b.z; bw[3][c]=b.w; tb[c]=b;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    { uint m=lid&15u, g0=lid>>4, g1=g0+8u, k0=g0*4u, k1=g1*4u;\n"
  "      comb[g0][m]=(tb[k0]&(-(m&1u)))^(tb[k0+1u]&(-((m>>1)&1u)))\n"
  "                ^(tb[k0+2u]&(-((m>>2)&1u)))^(tb[k0+3u]&(-((m>>3)&1u)));\n",

  "      comb[g1][m]=(tb[k1]&(-(m&1u)))^(tb[k1+1u]&(-((m>>1)&1u)))\n"
  "                ^(tb[k1+2u]&(-((m>>2)&1u)))^(tb[k1+3u]&(-((m>>3)&1u)));\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    threadgroup const uint *pa=aw[word], *pb=bw[word];\n",

  "    for (uint gg=0u; gg<16u; gg++) {\n"
  "      uint k0=gg*4u;\n"
  "      uint ma=((pa[k0]>>sh)&1u)|(((pa[k0+1u]>>sh)&1u)<<1)\n"
  "            |(((pa[k0+2u]>>sh)&1u)<<2)|(((pa[k0+3u]>>sh)&1u)<<3);\n"
  "      uint mb=((pb[k0]>>sh)&1u)|(((pb[k0+1u]>>sh)&1u)<<1)\n"
  "            |(((pb[k0+2u]>>sh)&1u)<<2)|(((pb[k0+3u]>>sh)&1u)<<3);\n"
  "      ab^=comb[gg][ma]; bb^=comb[gg][mb];\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n"
  "  part_ab[(ulong)tgid*128u+lid]=ab; part_bb[(ulong)tgid*128u+lid]=bb;\n}\n",
  "kernel void inner_both_reduce(device const uint4 *p1 [[buffer(0)]],\n"
  "  device const uint4 *p2 [[buffer(1)]], device uint4 *out [[buffer(2)]],\n"
  "  constant InnerParams &ip [[buffer(3)]], uint lid [[thread_index_in_threadgroup]]) {\n"
  "  uint4 ab=uint4(0), bb=uint4(0);\n"
  "  for (uint g=0; g<ip.num_groups; g++) { ab^=p1[(ulong)g*128u+lid]; bb^=p2[(ulong)g*128u+lid]; }\n"
  "  out[lid]=ab; out[128u+lid]=bb;\n}\n",

  "kernel void inner_single_partial(device const uint4 *a_in [[buffer(0)]],\n"
  "  device const uint4 *b_in [[buffer(1)]], device uint4 *p1 [[buffer(2)]],\n"
  "  constant InnerParams &ip [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
  "  uint lid [[thread_index_in_threadgroup]]) {\n"
  "  uint c0=(uint)(((ulong)ip.ncols*tgid)/ip.num_groups);\n"
  "  uint c1=(uint)(((ulong)ip.ncols*(tgid+1u))/ip.num_groups);\n"
  "  threadgroup uint4 ta[128], tb[128]; uint w=lid>>5, bm=1u<<(lid&31u); uint4 acc=uint4(0);\n",

  "  for (uint base=c0; base<c1; base+=128u) {\n"
  "    uint tile=min(128u,c1-base);\n"
  "    if (lid<tile) { ta[lid]=a_in[base+lid]; tb[lid]=b_in[base+lid]; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint k=0; k<tile; k++) acc^=select(uint4(0),tb[k],(ta[k][w]&bm)!=0u);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
  "  p1[(ulong)tgid*128u+lid]=acc;\n}\n",

  "kernel void inner_single_reduce(device const uint4 *p1 [[buffer(0)]],\n"
  "  device uint4 *out [[buffer(1)]], constant InnerParams &ip [[buffer(2)]],\n"
  "  uint lid [[thread_index_in_threadgroup]]) {\n"
  "  uint4 acc=uint4(0); for (uint g=0; g<ip.num_groups; g++) acc^=p1[(ulong)g*128u+lid];\n"
  "  out[lid]=acc;\n}\n"
  "struct UpdateParams { uint4 mask0; uint ncols; uint use_f; uint p0; uint p1;\n"
  "  uint4 tbl_D[512]; uint4 tbl_E[512]; uint4 tbl_F[512]; uint4 tbl_DX[512]; };\n",

  "kernel void vec_update_fused(device const uint4 *v0 [[buffer(0)]],\n"
  "  device const uint4 *v1 [[buffer(1)]], device const uint4 *v2 [[buffer(2)]],\n"
  "  device uint4 *vnext [[buffer(3)]], device uint4 *x_vec [[buffer(4)]],\n"
  "  device const UpdateParams *u [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
  "  if (gid>=u->ncols) return;\n",
  "  uint4 cv0=v0[gid], cv1=v1[gid];\n"
  "  uint4 cvn=(vnext[gid]&u->mask0)^apply_nibble_128_dev(cv0,u->tbl_D)^apply_nibble_128_dev(cv1,u->tbl_E);\n"
  "  if (u->use_f!=0u) cvn^=apply_nibble_128_dev(v2[gid],u->tbl_F);\n"
  "  vnext[gid]=cvn; x_vec[gid]^=apply_nibble_128_dev(cv0,u->tbl_DX);\n}\n",
  NULL
};

typedef struct { uint32_t ncols, dense_slabs, num_groups, pad; } nla_m_dense_p_t;
typedef struct { uint32_t row_begin, row_count, add_mode, pad; } nla_m_band_p_t;
typedef struct { uint32_t ncols, dense_slabs, add_mode, has_u16; } nla_m_csc_p_t;
typedef struct { uint32_t ncols, num_groups; } nla_m_inner_p_t;
typedef struct {
  uint32_t mask0[4];
  uint32_t ncols, use_f, p0, p1;
  nla_vec_t tbl_D[512], tbl_E[512], tbl_F[512], tbl_DX[512];
} nla_m_update_p_t;

typedef struct {
  nla_metal_rt_t rt;
  nla_objc_id dev;
  nla_objc_id queue;
  nla_objc_id lib;
  nla_objc_id pso_dense_partial;
  nla_objc_id pso_dense_reduce;
  nla_objc_id pso_csr_tg;
  nla_objc_id pso_csr_s32;
  nla_objc_id pso_csr_s16;
  nla_objc_id pso_csr_s2;
  nla_objc_id pso_csc_u16_s8;
  nla_objc_id pso_csc_u32_s4;
  nla_objc_id pso_dense_extra;
  nla_objc_id pso_inner_both_p;
  nla_objc_id pso_inner_both_r;
  nla_objc_id pso_inner_s_p;
  nla_objc_id pso_inner_s_r;
  nla_objc_id pso_vec_update;

  nla_objc_id buf_csr_off[NLA_METAL_MAX_STRIPES];
  nla_objc_id buf_csr_cols[NLA_METAL_MAX_STRIPES];
  nla_objc_id buf_csc_u16_off;
  nla_objc_id buf_csc_u16_rows;
  nla_objc_id buf_csc_u32_off[NLA_METAL_MAX_STRIPES];
  nla_objc_id buf_csc_u32_rows[NLA_METAL_MAX_STRIPES];
  nla_objc_id buf_dense_bits;
  nla_objc_id buf_dense_part;
  nla_objc_id buf_dense_tbl;
  nla_objc_id buf_w;
  nla_objc_id buf_inner_p1;
  nla_objc_id buf_inner_p2;
  nla_objc_id buf_inner_p3;
  nla_objc_id buf_inner_out;
  nla_objc_id buf_update;

  uint32_t ncols, sparse_rows, dense_slabs;
  uint32_t dense_groups, inner_groups;
  uint32_t csr_nstripes, csc_nstripes;
  uint32_t stripe_band[NLA_METAL_MAX_STRIPES][3];
} nla_metal_ctx_t;

static void nla_metal_release(const nla_metal_rt_t *rt, nla_objc_id *p) {
  if (*p != NULL) {
    nla_mv0(rt, *p, rt->s_release);
    *p = NULL;
  }
}

static nla_objc_id nla_metal_make_pso(const nla_metal_rt_t *rt, nla_objc_id dev,
                                      nla_objc_id lib, const char *name) {
  nla_objc_id (*fn_new_fn)(nla_objc_id, nla_objc_sel, nla_objc_id);
  nla_objc_id (*fn_new_pso)(nla_objc_id, nla_objc_sel, nla_objc_id, nla_objc_id *);
  nla_objc_id nsname = nla_nsstr(rt, name);
  nla_objc_id fn, err = NULL, pso;
  if (nsname == NULL)
    return NULL;
  memcpy(&fn_new_fn, &rt->msgSend, sizeof(fn_new_fn));
  memcpy(&fn_new_pso, &rt->msgSend, sizeof(fn_new_pso));
  fn = fn_new_fn(lib, rt->s_newFunctionWithName, nsname);
  if (fn == NULL)
    return NULL;
  pso = fn_new_pso(dev, rt->s_newComputePipelineState, fn, &err);
  nla_mv0(rt, fn, rt->s_release);
  if (pso != NULL &&
      (nla_mu64(rt, pso, rt->s_maxTotalThreadsPerThreadgroup) < UINT64_C(256) ||
       nla_mu64(rt, pso, rt->s_threadExecutionWidth) != UINT64_C(32))) {
    nla_mv0(rt, pso, rt->s_release);
    return NULL;
  }
  return pso;
}

static nla_objc_id nla_metal_upload(const nla_metal_rt_t *rt, nla_objc_id dev,
                                    nla_objc_id queue, const void *data,
                                    size_t bytes) {
  void *ap = rt->poolPush();
  size_t alloc_bytes = bytes != 0 ? bytes : 16U;
  nla_objc_id dst = nla_m_buf_len(rt, dev, alloc_bytes, NLA_MTL_STORAGE_PRIVATE);
  if (dst == NULL) {
    rt->poolPop(ap);
    return NULL;
  }
  if (data != NULL && bytes != 0) {
    nla_objc_id stage = nla_m_buf_bytes(rt, dev, data, bytes,
                                        NLA_MTL_STORAGE_SHARED);
    nla_objc_id cb, blit;
    int ok = 0;
    if (stage == NULL) {
      nla_mv0(rt, dst, rt->s_release);
      rt->poolPop(ap);
      return NULL;
    }
    cb = nla_m0(rt, queue, rt->s_commandBuffer);
    blit = cb != NULL ? nla_m0(rt, cb, rt->s_blitCommandEncoder) : NULL;
    if (blit != NULL) {
      nla_m_blit_copy(rt, blit, stage, 0, dst, 0, bytes);
      nla_mv0(rt, blit, rt->s_endEncoding);
      ok = nla_metal_commit_wait(rt, cb);
    }
    nla_mv0(rt, stage, rt->s_release);
    if (!ok) {
      nla_mv0(rt, dst, rt->s_release);
      rt->poolPop(ap);
      return NULL;
    }
  }
  rt->poolPop(ap);
  return dst;
}

static int nla_metal_zero(const nla_metal_rt_t *rt, nla_objc_id queue,
                          nla_objc_id buf, size_t bytes) {
  void *ap = rt->poolPush();
  nla_objc_id cb = nla_m0(rt, queue, rt->s_commandBuffer);
  nla_objc_id blit = cb != NULL ? nla_m0(rt, cb, rt->s_blitCommandEncoder) : NULL;
  int ok = 0;
  if (blit != NULL) {
    nla_m_blit_fill(rt, blit, buf, 0, bytes, 0);
    nla_mv0(rt, blit, rt->s_endEncoding);
    ok = nla_metal_commit_wait(rt, cb);
  }
  rt->poolPop(ap);
  return ok;
}

static int nla_metal_download(const nla_metal_rt_t *rt, nla_objc_id dev,
                              nla_objc_id queue, nla_objc_id src,
                              void *dst, size_t bytes) {
  void *ap = rt->poolPush();
  nla_objc_id stage = nla_m_buf_len(rt, dev, bytes, NLA_MTL_STORAGE_SHARED);
  nla_objc_id cb, blit;
  int ok = 0;
  if (stage == NULL) {
    rt->poolPop(ap);
    return 0;
  }
  cb = nla_m0(rt, queue, rt->s_commandBuffer);
  blit = cb != NULL ? nla_m0(rt, cb, rt->s_blitCommandEncoder) : NULL;
  if (blit != NULL) {
    nla_m_blit_copy(rt, blit, src, 0, stage, 0, bytes);
    nla_mv0(rt, blit, rt->s_endEncoding);
    ok = nla_metal_commit_wait(rt, cb);
    if (ok)
      memcpy(dst, nla_m_contents(rt, stage), bytes);
  }
  nla_mv0(rt, stage, rt->s_release);
  rt->poolPop(ap);
  return ok;
}

static void nla_metal_ctx_destroy(nla_metal_ctx_t *ctx) {
  uint32_t s;
  const nla_metal_rt_t *rt = &ctx->rt;
  void *ap;
  if (rt->msgSend == NULL)
    return;
  ap = rt->poolPush();
  for (s = 0; s < NLA_METAL_MAX_STRIPES; s++) {
    nla_metal_release(rt, &ctx->buf_csr_off[s]);
    nla_metal_release(rt, &ctx->buf_csr_cols[s]);
    nla_metal_release(rt, &ctx->buf_csc_u32_off[s]);
    nla_metal_release(rt, &ctx->buf_csc_u32_rows[s]);
  }
  nla_metal_release(rt, &ctx->buf_csc_u16_off);
  nla_metal_release(rt, &ctx->buf_csc_u16_rows);
  nla_metal_release(rt, &ctx->buf_dense_bits);
  nla_metal_release(rt, &ctx->buf_dense_part);
  nla_metal_release(rt, &ctx->buf_dense_tbl);
  nla_metal_release(rt, &ctx->buf_w);
  nla_metal_release(rt, &ctx->buf_inner_p1);
  nla_metal_release(rt, &ctx->buf_inner_p2);
  nla_metal_release(rt, &ctx->buf_inner_p3);
  nla_metal_release(rt, &ctx->buf_inner_out);
  nla_metal_release(rt, &ctx->buf_update);
  nla_metal_release(rt, &ctx->pso_dense_partial);
  nla_metal_release(rt, &ctx->pso_dense_reduce);
  nla_metal_release(rt, &ctx->pso_csr_tg);
  nla_metal_release(rt, &ctx->pso_csr_s32);
  nla_metal_release(rt, &ctx->pso_csr_s16);
  nla_metal_release(rt, &ctx->pso_csr_s2);
  nla_metal_release(rt, &ctx->pso_csc_u16_s8);
  nla_metal_release(rt, &ctx->pso_csc_u32_s4);
  nla_metal_release(rt, &ctx->pso_dense_extra);
  nla_metal_release(rt, &ctx->pso_inner_both_p);
  nla_metal_release(rt, &ctx->pso_inner_both_r);
  nla_metal_release(rt, &ctx->pso_inner_s_p);
  nla_metal_release(rt, &ctx->pso_inner_s_r);
  nla_metal_release(rt, &ctx->pso_vec_update);
  nla_metal_release(rt, &ctx->lib);
  nla_metal_release(rt, &ctx->queue);
  nla_metal_release(rt, &ctx->dev);
  rt->poolPop(ap);
}

static int nla_metal_init_device(nla_metal_ctx_t *ctx, int verbose) {
  const nla_metal_rt_t *rt = &ctx->rt;
  nla_objc_id (*fn_new_lib)(nla_objc_id, nla_objc_sel, nla_objc_id,
                            nla_objc_id, nla_objc_id *);
  void *ap;
  size_t total_len = 0, pos = 0, ci;
  char *src;
  nla_objc_id nssrc, opts_cls, opts, err = NULL;

  memset(ctx, 0, sizeof(*ctx));
  if (!nla_metal_rt_init(&ctx->rt))
    return 0;

  ap = rt->poolPush();
  ctx->dev = rt->createDevice();
  if (ctx->dev == NULL) {
    rt->poolPop(ap);
    return 0;
  }
  ctx->queue = nla_m0(rt, ctx->dev, rt->s_newCommandQueue);
  if (ctx->queue == NULL) {
    rt->poolPop(ap);
    nla_metal_ctx_destroy(ctx);
    return 0;
  }

  if (verbose > 2) {
    nla_objc_id nm = nla_m0(rt, ctx->dev, rt->s_name);
    uint64_t ws = nla_mu64(rt, ctx->dev, rt->s_recommendedMaxWorkingSetSize);
    int uni = nla_mbool(rt, ctx->dev, rt->s_hasUnifiedMemory);
    printf("# siqs Lanczos Metal GPU: %s (unified=%s, maxWorkingSet=%.1f GiB)\n",
           nla_mcstr(rt, nm), uni ? "yes" : "no",
           (double)ws / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);
  }

  for (ci = 0; nla_metal_msl_chunks[ci] != NULL; ci++)
    total_len += strlen(nla_metal_msl_chunks[ci]);
  src = (char *)malloc(total_len + 1U);
  if (src == NULL) {
    rt->poolPop(ap);
    nla_metal_ctx_destroy(ctx);
    return 0;
  }
  for (ci = 0; nla_metal_msl_chunks[ci] != NULL; ci++) {
    size_t len = strlen(nla_metal_msl_chunks[ci]);
    memcpy(src + pos, nla_metal_msl_chunks[ci], len);
    pos += len;
  }
  src[pos] = '\0';

  nssrc = nla_nsstr(rt, src);
  free(src);
  opts_cls = rt->getClass("MTLCompileOptions");
  opts = opts_cls != NULL
      ? nla_m0(rt, nla_m0(rt, opts_cls, rt->s_alloc), rt->s_init)
      : NULL;
  if (nssrc == NULL || opts == NULL) {
    if (opts != NULL)
      nla_mv0(rt, opts, rt->s_release);
    rt->poolPop(ap);
    nla_metal_ctx_destroy(ctx);
    return 0;
  }
  memcpy(&fn_new_lib, &rt->msgSend, sizeof(fn_new_lib));
  ctx->lib = fn_new_lib(ctx->dev, rt->s_newLibraryWithSource, nssrc, opts, &err);
  nla_mv0(rt, opts, rt->s_release);
  if (ctx->lib == NULL) {
    if (verbose > 0 && err != NULL) {
      nla_objc_id desc = nla_m0(rt, err, rt->s_localizedDescription);
      fprintf(stderr, "lanczos-metal: MSL compile failed: %s\n",
              nla_mcstr(rt, desc));
    }
    rt->poolPop(ap);
    nla_metal_ctx_destroy(ctx);
    return 0;
  }

  ctx->pso_dense_partial = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "dense_fwd_partial");
  ctx->pso_dense_reduce  = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "dense_fwd_reduce_tbl");
  ctx->pso_csr_tg        = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "csr_spmv_tg");
  ctx->pso_csr_s32       = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "csr_spmv_simd32");
  ctx->pso_csr_s16       = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "csr_spmv_simd16");
  ctx->pso_csr_s2        = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "csr_spmv_simd2");
  ctx->pso_csc_u16_s8    = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "csc_u16_s8");
  ctx->pso_csc_u32_s4    = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "csc_u32_s4");
  ctx->pso_dense_extra   = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "dense_trans_extra");
  ctx->pso_inner_both_p  = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "inner_both_partial");
  ctx->pso_inner_both_r  = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "inner_both_reduce");
  ctx->pso_inner_s_p     = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "inner_single_partial");
  ctx->pso_inner_s_r     = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "inner_single_reduce");
  ctx->pso_vec_update    = nla_metal_make_pso(rt, ctx->dev, ctx->lib, "vec_update_fused");
  rt->poolPop(ap);

  if (ctx->pso_dense_partial == NULL || ctx->pso_dense_reduce == NULL ||
      ctx->pso_csr_tg == NULL || ctx->pso_csr_s32 == NULL ||
      ctx->pso_csr_s16 == NULL || ctx->pso_csr_s2 == NULL ||
      ctx->pso_csc_u16_s8 == NULL || ctx->pso_csc_u32_s4 == NULL ||
      ctx->pso_dense_extra == NULL ||
      ctx->pso_inner_both_p == NULL || ctx->pso_inner_both_r == NULL ||
      ctx->pso_inner_s_p == NULL || ctx->pso_inner_s_r == NULL ||
      ctx->pso_vec_update == NULL) {
    nla_metal_ctx_destroy(ctx);
    return 0;
  }
  return 1;
}

static int nla_metal_upload_matrix(nla_metal_ctx_t *ctx,
                                   const nla_matrix_t *matrix, int verbose) {
  const nla_metal_rt_t *rt = &ctx->rt;
  uint32_t ncols, srows, csr_w, csr_ns, u16_limit, tail_rows, csc_w, csc_ns;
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
  csr_w = NLA_METAL_CSR_COLS;
  csr_ns = (csr_w >= ncols) ? 1U : (((ncols - 1U) / csr_w) + 1U);
  u16_limit = (srows < 65536U) ? srows : 65536U;
  tail_rows = srows - u16_limit;
  csc_w = (tail_rows > NLA_METAL_CSC_ROWS)
            ? NLA_METAL_CSC_ROWS : (tail_rows ? tail_rows : 1U);
  csc_ns = (tail_rows == 0U)
             ? 0U : ((csc_w >= tail_rows) ? 1U : (((tail_rows - 1U) / csc_w) + 1U));
  if (csr_ns > NLA_METAL_MAX_STRIPES || csc_ns > NLA_METAL_MAX_STRIPES)
    return 0;

  ctx->ncols = ncols;
  ctx->sparse_rows = srows;
  ctx->dense_slabs = matrix->dense_slabs;
  ctx->dense_groups = (matrix->dense_slabs <= 4U) ? 512U : 256U;
  ctx->inner_groups = 512U;
  ctx->csr_nstripes = csr_ns;
  ctx->csc_nstripes = csc_ns;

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

  /* 1. Build 512k-col striped CSR */
  for (s = 0; s < csr_ns; s++) {
    uint32_t c0 = s * csr_w;
    uint32_t c1 = (s + 1U < csr_ns) ? (c0 + csr_w) : ncols;
    uint32_t *off = (uint32_t *)calloc((size_t)srows + 1U, sizeof(*off));
    uint32_t *cur = NULL, *ccols = NULL;
    uint64_t snnz = 0;
    uint32_t b0 = 0, b1 = 0, b2 = 0;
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
    if (snnz > (uint64_t)(UINT32_MAX - 256U)) {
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

    ctx->buf_csr_off[s] = nla_metal_upload(rt, ctx->dev, ctx->queue, off,
                                           ((size_t)srows + 1U) * 4U);
    ctx->buf_csr_cols[s] = nla_metal_upload(rt, ctx->dev, ctx->queue, ccols,
                                            (size_t)snnz * 4U);
    free(ccols);
    free(off);
    if (ctx->buf_csr_off[s] == NULL || ctx->buf_csr_cols[s] == NULL) {
      free(u32_pos);
      free(rs_pos);
      return 0;
    }
  }

  /* 2. Build hybrid u16 head (rows < 65536) + striped u32 tail CSC */
  {
    uint32_t *off16 = (uint32_t *)calloc((size_t)ncols + 1U, sizeof(*off16));
    uint16_t *rows16_out = NULL;
    uint32_t *tail_off[NLA_METAL_MAX_STRIPES];
    uint32_t *tail_rows_out[NLA_METAL_MAX_STRIPES];
    uint64_t tail_cnt[NLA_METAL_MAX_STRIPES];
    uint64_t pos16 = 0;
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
              uint32_t ts = (rv - u16_limit) / csc_w;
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
                uint32_t ts = (rv - u16_limit) / csc_w;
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
            uint32_t ts = (rv - u16_limit) / csc_w;
            tail_off[ts][c + 1U]++;
            tail_cnt[ts]++;
          }
        }
      }
    }

    if (u16_nnz > (uint64_t)(UINT32_MAX - 16U))
      goto csc_fail;
    for (c = 0; c < ncols; c++)
      off16[c + 1U] += off16[c];
    rows16_out = (uint16_t *)malloc((size_t)(u16_nnz ? u16_nnz : 1U) *
                                    sizeof(*rows16_out));
    if (rows16_out == NULL)
      goto csc_fail;
    for (s = 0; s < csc_ns; s++) {
      if (tail_cnt[s] > (uint64_t)(UINT32_MAX - 16U))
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
      uint32_t *cur32[NLA_METAL_MAX_STRIPES];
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
              uint32_t ts = (rv - u16_limit) / csc_w;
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
                uint32_t ts = (rv - u16_limit) / csc_w;
                tail_rows_out[ts][cur32[ts][c]++] = rv;
              }
            }
          }
        }
      }
      for (s = 0; s < csc_ns; s++) free(cur32[s]);
      free(cur16);
    } else {
      uint64_t tail_pos[NLA_METAL_MAX_STRIPES];
      memset(tail_pos, 0, sizeof(tail_pos));
      for (c = 0; c < ncols; c++) {
        uint32_t k, w = matrix->owned_cols[c].weight;
        const uint32_t *d = matrix->owned_cols[c].data;
        for (k = 0; k < w; k++) {
          uint32_t rv = d[k];
          if (rv < u16_limit)
            rows16_out[pos16++] = (uint16_t)rv;
          else {
            uint32_t ts = (rv - u16_limit) / csc_w;
            tail_rows_out[ts][tail_pos[ts]++] = rv;
          }
        }
      }
    }

    ctx->buf_csc_u16_off = nla_metal_upload(rt, ctx->dev, ctx->queue, off16,
                                            ((size_t)ncols + 1U) * 4U);
    ctx->buf_csc_u16_rows = nla_metal_upload(rt, ctx->dev, ctx->queue,
                                             rows16_out, (size_t)u16_nnz * 2U);
    free(rows16_out); rows16_out = NULL;
    free(off16);      off16 = NULL;
    if (ctx->buf_csc_u16_off == NULL || ctx->buf_csc_u16_rows == NULL)
      goto csc_fail;
    for (s = 0; s < csc_ns; s++) {
      ctx->buf_csc_u32_off[s] = nla_metal_upload(
          rt, ctx->dev, ctx->queue, tail_off[s], ((size_t)ncols + 1U) * 4U);
      ctx->buf_csc_u32_rows[s] = nla_metal_upload(
          rt, ctx->dev, ctx->queue, tail_rows_out[s],
          (size_t)tail_cnt[s] * 4U);
      free(tail_rows_out[s]); tail_rows_out[s] = NULL;
      free(tail_off[s]);      tail_off[s] = NULL;
      if (ctx->buf_csc_u32_off[s] == NULL || ctx->buf_csc_u32_rows[s] == NULL)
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
    printf("# siqs Lanczos Metal stripes: csr=%u (w=%uk), csc=%u "
           "(u16=%lu [%.1f%%], tail_w=%uk), dense_slabs=%u\n",
           csr_ns, csr_w / 1024U, csc_ns,
           (unsigned long)u16_nnz,
           total_sparse ? 100.0 * (double)u16_nnz / (double)total_sparse : 0.0,
           csc_w / 1024U, ctx->dense_slabs);
    fflush(stdout);
  }

  ctx->buf_dense_bits = nla_metal_upload(
      rt, ctx->dev, ctx->queue, matrix->dense_bits,
      (size_t)ctx->dense_slabs * (size_t)ncols * 8U);
  ctx->buf_dense_part = nla_metal_upload(
      rt, ctx->dev, ctx->queue, NULL,
      (size_t)ctx->dense_slabs * ctx->dense_groups * 64U * 16U);
  ctx->buf_dense_tbl = nla_metal_upload(
      rt, ctx->dev, ctx->queue, NULL,
      (size_t)ctx->dense_slabs * 256U * 16U);
  ctx->buf_w = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL,
                                (size_t)srows * 16U);
  ctx->buf_inner_p1 = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL,
                                       (size_t)ctx->inner_groups * 128U * 16U);
  ctx->buf_inner_p2 = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL,
                                       (size_t)ctx->inner_groups * 128U * 16U);
  ctx->buf_inner_p3 = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL,
                                       (size_t)ctx->inner_groups * 128U * 16U);
  {
    void *ap = rt->poolPush();
    ctx->buf_inner_out = nla_m_buf_len(rt, ctx->dev, 384U * 16U,
                                       NLA_MTL_STORAGE_SHARED);
    ctx->buf_update = nla_m_buf_len(rt, ctx->dev, sizeof(nla_m_update_p_t),
                                    NLA_MTL_STORAGE_SHARED);
    rt->poolPop(ap);
  }

  return ctx->buf_dense_bits != NULL && ctx->buf_dense_part != NULL &&
         ctx->buf_dense_tbl != NULL && ctx->buf_w != NULL &&
         ctx->buf_inner_p1 != NULL && ctx->buf_inner_p2 != NULL &&
         ctx->buf_inner_p3 != NULL && ctx->buf_inner_out != NULL &&
         ctx->buf_update != NULL;
}

static void nla_metal_encode_csr_band(const nla_metal_ctx_t *ctx,
                                      nla_objc_id enc, uint32_t s,
                                      nla_objc_id buf_in, uint32_t r0,
                                      uint32_t r1, uint32_t add, int width) {
  const nla_metal_rt_t *rt = &ctx->rt;
  nla_m_band_p_t bp;
  nla_objc_id pso;
  uint32_t rpt;
  if (r1 <= r0)
    return;
  bp.row_begin = r0;
  bp.row_count = r1 - r0;
  bp.add_mode = add;
  bp.pad = 0;
  if (width == 256) {
    nla_m_set_pso(rt, enc, ctx->pso_csr_tg);
    nla_m_set_buf(rt, enc, ctx->buf_csr_off[s], 0, 0);
    nla_m_set_buf(rt, enc, ctx->buf_csr_cols[s], 0, 1);
    nla_m_set_buf(rt, enc, buf_in, 0, 2);
    nla_m_set_buf(rt, enc, ctx->buf_w, 0, 3);
    nla_m_set_bytes(rt, enc, &bp, sizeof(bp), 4);
    nla_m_dispatch(rt, enc, bp.row_count, 1, 1, 256, 1, 1);
    return;
  }
  rpt = (width == 32) ? 8U : (width == 16 ? 16U : 128U);
  pso = (width == 32) ? ctx->pso_csr_s32
                      : (width == 16 ? ctx->pso_csr_s16 : ctx->pso_csr_s2);
  nla_m_set_pso(rt, enc, pso);
  nla_m_set_buf(rt, enc, ctx->buf_csr_off[s], 0, 0);
  nla_m_set_buf(rt, enc, ctx->buf_csr_cols[s], 0, 1);
  nla_m_set_buf(rt, enc, buf_in, 0, 2);
  nla_m_set_buf(rt, enc, ctx->buf_w, 0, 3);
  nla_m_set_bytes(rt, enc, &bp, sizeof(bp), 4);
  nla_m_dispatch(rt, enc, ((bp.row_count - 1U) / rpt) + 1U, 1, 1, 256, 1, 1);
}

static void nla_metal_encode_csr_stripe(const nla_metal_ctx_t *ctx,
                                        nla_objc_id enc, uint32_t s,
                                        nla_objc_id buf_in) {
  uint32_t add = (s > 0U) ? 1U : 0U;
  uint32_t b0 = ctx->stripe_band[s][0];
  uint32_t b1 = ctx->stripe_band[s][1];
  uint32_t b2 = ctx->stripe_band[s][2];
  nla_metal_encode_csr_band(ctx, enc, s, buf_in, 0U, b0, add, 256);
  nla_metal_encode_csr_band(ctx, enc, s, buf_in, b0, b1, add, 32);
  nla_metal_encode_csr_band(ctx, enc, s, buf_in, b1, b2, add, 16);
  nla_metal_encode_csr_band(ctx, enc, s, buf_in, b2, ctx->sparse_rows, add, 2);
}

static void nla_metal_encode_mul_sym(const nla_metal_ctx_t *ctx,
                                     nla_objc_id enc, nla_objc_id buf_in,
                                     nla_objc_id buf_out) {
  const nla_metal_rt_t *rt = &ctx->rt;
  nla_m_dense_p_t dp;
  uint32_t s;

  /* Wave 0: overlap dense_fwd_partial with CSR stripe 0 (disjoint buffers).
   * Within each CSR stripe, all 4 bands touch disjoint rows of buf_w. */
  dp.ncols = ctx->ncols;
  dp.dense_slabs = ctx->dense_slabs;
  dp.num_groups = ctx->dense_groups;
  dp.pad = 0U;
  if (ctx->dense_slabs > 0U) {
    nla_m_set_pso(rt, enc, ctx->pso_dense_partial);
    nla_m_set_buf(rt, enc, ctx->buf_dense_bits, 0, 0);
    nla_m_set_buf(rt, enc, buf_in, 0, 1);
    nla_m_set_buf(rt, enc, ctx->buf_dense_part, 0, 2);
    nla_m_set_bytes(rt, enc, &dp, sizeof(dp), 3);
    nla_m_dispatch(rt, enc, ctx->dense_groups, (ctx->dense_slabs + 3U) / 4U, 1, 64, 1, 1);
  }
  nla_metal_encode_csr_stripe(ctx, enc, 0U, buf_in);
  nla_m_barrier(rt, enc);

  /* Wave 1: overlap dense_fwd_reduce_tbl with CSR stripe 1 (if present). */
  if (ctx->dense_slabs > 0U) {
    nla_m_set_pso(rt, enc, ctx->pso_dense_reduce);
    nla_m_set_buf(rt, enc, ctx->buf_dense_part, 0, 0);
    nla_m_set_buf(rt, enc, ctx->buf_dense_tbl, 0, 1);
    nla_m_set_bytes(rt, enc, &dp, sizeof(dp), 2);
    nla_m_dispatch(rt, enc, ctx->dense_slabs, 1, 1, 256, 1, 1);
  }
  if (ctx->csr_nstripes > 1U)
    nla_metal_encode_csr_stripe(ctx, enc, 1U, buf_in);
  if (ctx->dense_slabs > 0U || ctx->csr_nstripes > 1U)
    nla_m_barrier(rt, enc);

  for (s = 2U; s < ctx->csr_nstripes; s++) {
    nla_metal_encode_csr_stripe(ctx, enc, s, buf_in);
    nla_m_barrier(rt, enc);
  }

  /* Split CSC: u16 head (8 threads/col, fused with dense slab 0) then 512k u32
   * tail stripes (4 threads/col), keeping each w_in stripe inside GPU L2. */
  {
    nla_m_csc_p_t cp;
    cp.ncols = ctx->ncols;
    cp.dense_slabs = ctx->dense_slabs;
    cp.add_mode = 0U;
    cp.has_u16 = 1U;
    nla_m_set_pso(rt, enc, ctx->pso_csc_u16_s8);
    nla_m_set_buf(rt, enc, ctx->buf_csc_u16_off, 0, 0);
    nla_m_set_buf(rt, enc, ctx->buf_csc_u16_rows, 0, 1);
    nla_m_set_buf(rt, enc, ctx->buf_w, 0, 2);
    nla_m_set_buf(rt, enc, ctx->buf_dense_bits, 0, 3);
    nla_m_set_buf(rt, enc, ctx->buf_dense_tbl, 0, 4);
    nla_m_set_buf(rt, enc, buf_out, 0, 5);
    nla_m_set_bytes(rt, enc, &cp, sizeof(cp), 6);
    nla_m_dispatch(rt, enc, ((ctx->ncols - 1U) / 32U) + 1U, 1, 1, 256, 1, 1);
    nla_m_barrier(rt, enc);

    if (ctx->csc_nstripes > 0U) {
      uint32_t tg4 = ((ctx->ncols - 1U) / 64U) + 1U;
      cp.add_mode = 1U;
      cp.has_u16 = 0U;
      for (s = 0; s < ctx->csc_nstripes; s++) {
        nla_m_set_pso(rt, enc, ctx->pso_csc_u32_s4);
        nla_m_set_buf(rt, enc, ctx->buf_csc_u32_off[s], 0, 0);
        nla_m_set_buf(rt, enc, ctx->buf_csc_u32_rows[s], 0, 1);
        nla_m_set_buf(rt, enc, ctx->buf_w, 0, 2);
        nla_m_set_buf(rt, enc, buf_out, 0, 3);
        nla_m_set_bytes(rt, enc, &cp, sizeof(cp), 4);
        nla_m_dispatch(rt, enc, tg4, 1, 1, 256, 1, 1);
        nla_m_barrier(rt, enc);
      }
    }
    if (ctx->dense_slabs > 1U) {
      cp.add_mode = 0U;
      cp.has_u16 = 0U;
      nla_m_set_pso(rt, enc, ctx->pso_dense_extra);
      nla_m_set_buf(rt, enc, ctx->buf_dense_bits, 0, 0);
      nla_m_set_buf(rt, enc, ctx->buf_dense_tbl, 0, 1);
      nla_m_set_buf(rt, enc, buf_out, 0, 2);
      nla_m_set_bytes(rt, enc, &cp, sizeof(cp), 3);
      nla_m_dispatch(rt, enc, ((ctx->ncols - 1U) / 1024U) + 1U, 1, 1, 256, 1, 1);
      nla_m_barrier(rt, enc);
    }
  }
}

static void nla_metal_encode_inner_both(const nla_metal_ctx_t *ctx,
                                        nla_objc_id enc, nla_objc_id buf_a,
                                        nla_objc_id buf_b) {
  const nla_metal_rt_t *rt = &ctx->rt;
  nla_m_inner_p_t ip;
  ip.ncols = ctx->ncols;
  ip.num_groups = ctx->inner_groups;
  nla_m_set_pso(rt, enc, ctx->pso_inner_both_p);
  nla_m_set_buf(rt, enc, buf_a, 0, 0);
  nla_m_set_buf(rt, enc, buf_b, 0, 1);
  nla_m_set_buf(rt, enc, ctx->buf_inner_p1, 0, 2);
  nla_m_set_buf(rt, enc, ctx->buf_inner_p2, 0, 3);
  nla_m_set_bytes(rt, enc, &ip, sizeof(ip), 4);
  nla_m_dispatch(rt, enc, ctx->inner_groups, 1, 1, 128, 1, 1);
  nla_m_barrier(rt, enc);

  nla_m_set_pso(rt, enc, ctx->pso_inner_both_r);
  nla_m_set_buf(rt, enc, ctx->buf_inner_p1, 0, 0);
  nla_m_set_buf(rt, enc, ctx->buf_inner_p2, 0, 1);
  nla_m_set_buf(rt, enc, ctx->buf_inner_out, 0, 2);
  nla_m_set_bytes(rt, enc, &ip, sizeof(ip), 3);
  nla_m_dispatch(rt, enc, 1, 1, 1, 128, 1, 1);
}

static void nla_metal_encode_inner_single(const nla_metal_ctx_t *ctx,
                                          nla_objc_id enc, nla_objc_id buf_a,
                                          nla_objc_id buf_b,
                                          size_t out_offset) {
  const nla_metal_rt_t *rt = &ctx->rt;
  nla_m_inner_p_t ip;
  ip.ncols = ctx->ncols;
  ip.num_groups = ctx->inner_groups;
  nla_m_set_pso(rt, enc, ctx->pso_inner_s_p);
  nla_m_set_buf(rt, enc, buf_a, 0, 0);
  nla_m_set_buf(rt, enc, buf_b, 0, 1);
  nla_m_set_buf(rt, enc, ctx->buf_inner_p3, 0, 2);
  nla_m_set_bytes(rt, enc, &ip, sizeof(ip), 3);
  nla_m_dispatch(rt, enc, ctx->inner_groups, 1, 1, 128, 1, 1);
  nla_m_barrier(rt, enc);

  nla_m_set_pso(rt, enc, ctx->pso_inner_s_r);
  nla_m_set_buf(rt, enc, ctx->buf_inner_p3, 0, 0);
  nla_m_set_buf(rt, enc, ctx->buf_inner_out, out_offset, 1);
  nla_m_set_bytes(rt, enc, &ip, sizeof(ip), 2);
  nla_m_dispatch(rt, enc, 1, 1, 1, 128, 1, 1);
}

static void nla_metal_fill_nibble_128(const nla_vec_t *mat, nla_vec_t *tbl) {
  nla_precompute_nibbles_u64(mat, tbl);
  nla_precompute_nibbles_u64(mat + 64U, tbl + 256U);
}

static uint64_t *nla_metal_lanczos_once(const nla_matrix_t *matrix,
                                        nla_metal_ctx_t *ctx,
                                        uint64_t *rng_state,
                                        uint64_t *result_mask,
                                        int verbose,
                                        la_lanczos_stats_t *stats,
                                        int *hw_error) {
  const nla_metal_rt_t *rt = &ctx->rt;
  uint32_t ncols = (uint32_t)matrix->ncols;
  size_t vec_bytes = (size_t)ncols * sizeof(nla_vec_t);
  nla_objc_id buf_v[3], buf_vnext = NULL, buf_x = NULL, buf_initial = NULL;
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
  int failed = 0;
  nla_vec_t *cpu_table = NULL, *cpu_x = NULL;
  uint64_t *result = NULL;

  buf_v[0] = buf_v[1] = buf_v[2] = NULL;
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

  buf_x       = nla_metal_upload(rt, ctx->dev, ctx->queue, cpu_x, vec_bytes);
  buf_v[0]    = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL, vec_bytes);
  buf_v[1]    = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL, vec_bytes);
  buf_v[2]    = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL, vec_bytes);
  buf_vnext   = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL, vec_bytes);
  buf_initial = nla_metal_upload(rt, ctx->dev, ctx->queue, NULL, vec_bytes);
  if (buf_x == NULL || buf_v[0] == NULL || buf_v[1] == NULL ||
      buf_v[2] == NULL || buf_vnext == NULL || buf_initial == NULL ||
      !nla_metal_zero(rt, ctx->queue, buf_v[1], vec_bytes) ||
      !nla_metal_zero(rt, ctx->queue, buf_v[2], vec_bytes)) {
    failed = 1;
    if (hw_error != NULL) *hw_error = 1;
    goto cleanup;
  }

  {
    void *ap = rt->poolPush();
    nla_objc_id cb = nla_m0(rt, ctx->queue, rt->s_commandBuffer);
    nla_objc_id enc = nla_m_compute_enc(rt, cb);
    nla_objc_id blit = NULL, enc2 = NULL;
    int ok = 0;
    if (enc != NULL) {
      nla_metal_encode_mul_sym(ctx, enc, buf_x, buf_v[0]);
      nla_mv0(rt, enc, rt->s_endEncoding);
      blit = nla_m0(rt, cb, rt->s_blitCommandEncoder);
    }
    if (blit != NULL) {
      nla_m_blit_copy(rt, blit, buf_v[0], 0, buf_initial, 0, vec_bytes);
      nla_mv0(rt, blit, rt->s_endEncoding);
      enc2 = nla_m_compute_enc(rt, cb);
    }
    if (enc2 != NULL) {
      nla_metal_encode_mul_sym(ctx, enc2, buf_v[0], buf_vnext);
      nla_metal_encode_inner_both(ctx, enc2, buf_v[0], buf_vnext);
      nla_metal_encode_inner_single(ctx, enc2, buf_v[0], buf_initial,
                                    256U * sizeof(nla_vec_t));
      nla_mv0(rt, enc2, rt->s_endEncoding);
      ok = nla_metal_commit_wait(rt, cb);
    }
    rt->poolPop(ap);
    if (!ok) {
      failed = 1;
      if (hw_error != NULL) *hw_error = 1;
      goto cleanup;
    }
  }

  for (;;) {
    const nla_vec_t *inner_res =
        (const nla_vec_t *)nla_m_contents(rt, ctx->buf_inner_out);
    nla_m_update_p_t *up =
        (nla_m_update_p_t *)nla_m_contents(rt, ctx->buf_update);
    nla_vec_t *swap;
    nla_objc_id bswap;
    int use_f;

    if (started >= 0.0 && (iteration & 7UL) == 0) {
      double now = nla_wall_now();
      if (now >= next_report) {
        printf("# siqs Lanczos Metal %.0f s into attempt, %lu iterations\n",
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
    nla_metal_fill_nibble_128(d, up->tbl_D);
    nla_small_transpose(d, temporary);
    nla_small_multiply(temporary, vt_v0[0], vt_v0_next, cpu_table);

    nla_small_multiply(winv[1], vt_a_v[0], e, cpu_table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      e[i] = nla_vec_and(e[i], mask0);
    nla_metal_fill_nibble_128(e, up->tbl_E);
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
      nla_metal_fill_nibble_128(f, up->tbl_F);
      nla_small_transpose(f, temporary);
      nla_small_multiply(temporary, vt_v0[2], f, cpu_table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        vt_v0_next[i] = nla_vec_xor(vt_v0_next[i], f[i]);
    }

    nla_small_multiply(winv[0], vt_v0[0], d, cpu_table);
    nla_metal_fill_nibble_128(d, up->tbl_DX);

    up->mask0[0] = (uint32_t)(mask0.w[0] & 0xffffffffU);
    up->mask0[1] = (uint32_t)(mask0.w[0] >> 32);
    up->mask0[2] = (uint32_t)(mask0.w[1] & 0xffffffffU);
    up->mask0[3] = (uint32_t)(mask0.w[1] >> 32);
    up->ncols = ncols;
    up->use_f = (uint32_t)use_f;

    {
      void *ap = rt->poolPush();
      nla_objc_id cb = nla_m0(rt, ctx->queue, rt->s_commandBuffer);
      nla_objc_id enc = nla_m_compute_enc(rt, cb);
      int ok = 0;
      if (enc != NULL) {
        nla_m_set_pso(rt, enc, ctx->pso_vec_update);
        nla_m_set_buf(rt, enc, buf_v[0], 0, 0);
        nla_m_set_buf(rt, enc, buf_v[1], 0, 1);
        nla_m_set_buf(rt, enc, buf_v[2], 0, 2);
        nla_m_set_buf(rt, enc, buf_vnext, 0, 3);
        nla_m_set_buf(rt, enc, buf_x, 0, 4);
        nla_m_set_buf(rt, enc, ctx->buf_update, 0, 5);
        nla_m_dispatch(rt, enc, ((ncols - 1U) / 256U) + 1U, 1, 1, 256, 1, 1);
        nla_m_barrier(rt, enc);

        nla_metal_encode_mul_sym(ctx, enc, buf_vnext, buf_v[2]);
        nla_metal_encode_inner_both(ctx, enc, buf_vnext, buf_v[2]);
        if (iteration < 3)
          nla_metal_encode_inner_single(ctx, enc, buf_vnext, buf_initial,
                                        256U * sizeof(nla_vec_t));

        nla_mv0(rt, enc, rt->s_endEncoding);
        ok = nla_metal_commit_wait(rt, cb);
      }
      rt->poolPop(ap);
      if (!ok) {
        failed = 1;
        if (hw_error != NULL) *hw_error = 1;
        break;
      }
    }

    bswap = buf_v[2]; buf_v[2] = buf_v[1]; buf_v[1] = buf_v[0];
    buf_v[0] = buf_vnext; buf_vnext = bswap;
    swap = winv[2]; winv[2] = winv[1]; winv[1] = winv[0]; winv[0] = swap;
    swap = vt_v0[2]; vt_v0[2] = vt_v0[1]; vt_v0[1] = vt_v0[0];
    vt_v0[0] = vt_v0_next; vt_v0_next = swap;
    swap = vt_a_v[1]; vt_a_v[1] = vt_a_v[0]; vt_a_v[0] = swap;
    swap = vt_a2_v[1]; vt_a2_v[1] = vt_a2_v[0]; vt_a2_v[0] = swap;
    memcpy(selected[1], selected[0], sizeof(selected[0]));
    dim1 = dim0;
    mask1 = mask0;

    if (iteration == 3)
      nla_metal_release(rt, &buf_initial);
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
    printf("# siqs Lanczos Metal attempt %s after %lu iterations (dimension %lu)\n",
           failed ? "failed" : "completed", iteration, dimensions_solved);
    fflush(stdout);
  }

  if (!failed) {
    nla_vec_t *cpu_v0 = (nla_vec_t *)nla_malloc(ncols, sizeof(*cpu_v0));
    nla_vec_t *bx = (nla_vec_t *)nla_calloc((size_t)matrix->image_rows,
                                            sizeof(*bx));
    nla_vec_t *bv = (nla_vec_t *)nla_calloc((size_t)matrix->image_rows,
                                            sizeof(*bv));
    nla_vec_t post_x[64], post_v[64];
    unsigned int dependencies;
    uint64_t actual_mask = 0;

    if (nla_metal_download(rt, ctx->dev, ctx->queue, buf_x, cpu_x, vec_bytes) &&
        nla_metal_download(rt, ctx->dev, ctx->queue, buf_v[0], cpu_v0,
                           vec_bytes)) {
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
          croak("lanczos-metal: computed dependencies failed verification");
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
  {
    void *ap = rt->poolPush();
    nla_metal_release(rt, &buf_initial);
    nla_metal_release(rt, &buf_vnext);
    nla_metal_release(rt, &buf_v[2]);
    nla_metal_release(rt, &buf_v[1]);
    nla_metal_release(rt, &buf_v[0]);
    nla_metal_release(rt, &buf_x);
    rt->poolPop(ap);
  }
  free(cpu_x);
  free(cpu_table);
  return result;
}

/* Classify Apple Silicon GPU tier via machdep.cpu.brand_string:
 *   0 = Base M-series (narrow shared bus, e.g. M1: CPU >= 4T beats GPU)
 *   1 = Pro tier (mid bus, e.g. M1 Pro: Metal wins from ~96k cols at >= 4T)
 *   2 = Max / Ultra / unknown (wide bus, e.g. M5 Max: Metal wins from 48k) */
static int nla_metal_chip_tier(void) {
  int (*fn_sysctl)(const char *, void *, size_t *, void *, size_t) = NULL;
  void *h = dlopen("/usr/lib/libSystem.B.dylib", RTLD_LAZY | RTLD_LOCAL);
  char brand[128];
  size_t len = sizeof(brand) - 1U;
  int tier = 2;
  if (h != NULL) {
    if (nla_metal_sym(h, "sysctlbyname", &fn_sysctl)) {
      memset(brand, 0, sizeof(brand));
      if (fn_sysctl("machdep.cpu.brand_string", brand, &len, NULL, 0) == 0) {
        brand[sizeof(brand) - 1U] = '\0';
        if (strstr(brand, "Max") != NULL || strstr(brand, "Ultra") != NULL)
          tier = 2;
        else if (strstr(brand, "Pro") != NULL)
          tier = 1;
        else if (strncmp(brand, "Apple M", 7) == 0)
          tier = 0;
      }
    }
    dlclose(h);
  }
  return tier;
}

static int nla_metal_want_auto(unsigned long ncols, uint32_t nthreads) {
  const char *env_no = getenv("SIQS_LANCZOS_NO_METAL");
  const char *env_yes = getenv("SIQS_LANCZOS_METAL");
  int tier;
  if (env_no != NULL && env_no[0] != '\0' && strcmp(env_no, "0") != 0)
    return 0;
  if (env_yes != NULL && env_yes[0] != '\0' && strcmp(env_yes, "0") != 0)
    return 1;
  tier = nla_metal_chip_tier();
  if (tier == 0)
    return nthreads < 4U && ncols >= (unsigned long)NLA_METAL_MIN_COLS;
  if (tier == 1) {
    unsigned long min_cols = nthreads < 4U
        ? (unsigned long)NLA_METAL_MIN_COLS
        : (unsigned long)NLA_METAL_MIN_COLS_PRO;
    return ncols >= min_cols;
  }
  return ncols >= (unsigned long)NLA_METAL_MIN_COLS;
}

#endif /* NLA_USE_METAL */
