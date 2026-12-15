#ifndef VERSAT_PRIVATE_INCLUDED
#define VERSAT_PRIVATE_INCLUDED

#include "versat_ai.h"

#include <stdbool.h>
#include <string.h>

#include "versat_accel.h"

#define ACCEL_ADD 0
#define ACCEL_RELU 0
#define ACCEL_MATMUL 0
#define ACCEL_SOFTMAX 0
#define ACCEL_BATCHNORM 0
#define ACCEL_LRN 0
#define ACCEL_GEMM 0

#define ACCEL_MAXPOOL 1
#define ACCEL_AVERAGEPOOL 1
#define ACCEL_CONV 1

// ======================================
// Global stuff (versat side)

extern VersatPrintf versat_printf;
extern MeasureTimeFunction versat_time;
extern ClearCache versat_clearCache;

#define EXP_MANTISSA_PRECISION 12
#define LOG_MANTISSA_PRECISION 12

#define EXP_MANTISSA_TABLE_SIZE (1 << (EXP_MANTISSA_PRECISION + 1))
#define EXP_TABLE_SIZE (256)
#define LOG_MANTISSA_TABLE_SIZE (1 << LOG_MANTISSA_PRECISION)

extern uint32_t *expMantissaTable;
extern uint32_t *expTable;
extern uint32_t *logMantissaTable;

static int32_t log2Val = 0x3f317218;

typedef struct Arena_t {
  void *mem;
  int used;
  int allocated;
} Arena;

extern Arena *arena;

#define MIN(A, B) (((A < B) ? (A) : (B)))
#define MAX(A, B) (((A > B) ? (A) : (B)))

#define SWAP(TYPE, A, B)                                                       \
  do {                                                                         \
    TYPE t = A;                                                                \
    A = B;                                                                     \
    B = t;                                                                     \
  } while (0)

// ======================================
// Dimensions
#define MAX_DIMS 6

typedef struct {
  int64_t data[MAX_DIMS];
  int size;
} Dimensions;

Dimensions CreateDimensions(int64_t *dims, int numberDims);
void Dimensions_PrependInPlace(
    Dimensions *dim, int value); // A bit slow, do not abuse if possible
void Dimensions_AppendInPlace(Dimensions *dim, int value);

Dimensions Dimensions_Cut_GetLeft(Dimensions dim, int amount);
Dimensions Dimensions_Cut_GetRight(Dimensions dim, int amount);

int Dimensions_TotalSize(Dimensions dim);

static inline int64_t GetDim(int64_t *dimArray, int dimSize, int index) {
  if (index < dimSize) {
    return MAX(dimArray[index], 1);
  }

  return 1;
}

static inline int64_t GetSize(int64_t *dimArray, int dimSize, int index) {
  if (index < dimSize) {
    if (dimArray[index] > 1) {
      return 1;
    }
  }

  return 0;
}

// ======================================
// AddressGen

typedef struct {
  int offsetAddressVars[MAX_DIMS];
  int addressVars[MAX_DIMS];
  int64_t properDims[MAX_DIMS];

  int64_t iterationDims[MAX_DIMS];
  int numberDims;
} AddressGen;

AddressGen StartAddress(int64_t *iterationDims, int64_t *properDims,
                        int numberDims);

// If dims is A x B x C and iterDims = 1 then A is iterated and B x C are not
// iterated. If iterDims = 2 then A x B are iterated and C is not and so on.
// iterDims = 0 means no iteration.
AddressGen StartAddressFromDims(Dimensions dims, int iterDims);

int Address_GetDim(AddressGen *gen, int index);
void Address_Print(AddressGen *gen);
int Address_GetValue(AddressGen *gen);
bool Address_IsValid(AddressGen *gen);
void Address_Advance(AddressGen *gen);
void Address_AdvanceAxis(AddressGen *gen, int axisToAdvance);
void Address_Restart(AddressGen *gen);

AddressGen Address_Map(AddressGen *in, int64_t *biggerDim, int *stride);
// TODO: Need to standardize this stuff eventually.
AddressGen Address_Map2(AddressGen *in, int64_t *biggerDim, int *stride,
                        int *offset);

// ======================================
// KernelGen

/*
  A Kernel gen is basically a subiterator that starts from the position on the
  parent AddressGen and iterates a subsection of a subsection of the dimensions.

  If we have an AddressGen that iterates over A,B,C,D then as an example we can
  create a KernelGen that iterates over C,D and the iteration can be bounded to
  a smaller "rectangle" like a 3x3 area over the C,D dimensions. Note that the
  KernelGen always starts from the AddressGen position. Furthermore, because the
  KernelGen can "escape" over the given dimensions, we provide a
  Kernel_IsInsidePad that returns true if the KernelGen is outside the
  boundaries of the provided dimensions. In this case the Kernel_GetValue
  function returns garbage and should not be used.

  TODO: We probably can augment the AddressGen struct to support this usecase
  so that we can return an AddressGen struct that returns the same indexes
  that this would return. I do not think there is a need to have a separate
  struct for this, altough not sure about it.
*/

typedef struct {
  int kernelVars[MAX_DIMS]; // Current state

  int addressGenVars[MAX_DIMS]; // The value of the address vars at the start of
                                // the kernel iteration.
  int addressIterDims[MAX_DIMS];   // The original iteration dimensions. Kernel
                                   // does not iterate outside of the original
                                   // address gen space.
  int addressProperDims[MAX_DIMS]; // The original dimensions. Need to figure
                                   // out if we are inside pad or not.

  int kernelDims[MAX_DIMS];
  int kernelDilations[MAX_DIMS]; // NOTE: Not properly tested, do not rely on
                                 // dilations being correct
  int numberDims;
} KernelGen;

KernelGen StartKernel(AddressGen *address, int *kernelDims, int kernelSize);
KernelGen StartKernel_IterateOneDimOnly(AddressGen *address, int dimToIterate,
                                        int start, int end);

void Kernel_PrintShort(KernelGen *gen);
void Kernel_Print(KernelGen *gen);
int Kernel_GetValue(KernelGen *gen);
bool Kernel_IsValid(KernelGen *gen);
bool Kernel_IsInsidePad(KernelGen *gen);
void Kernel_Advance(KernelGen *gen);

// ======================================
// Arena (Temporary)
// TODO: All arena stuff eventually must be removed. Do not want to allocate
// stuff mid inference if possible.

struct Arena_t;
typedef struct Arena_t Arena;

// ======================================
// Tensor stuff that depends on Arena (Temporary)
typedef struct {
  Dimensions dims;
  float *data;
} Tensor;

// NOTE: Very important. We are currently allocating stuff but we will
// eventually remove all the memory allocations and push them to outside this
// code. We want to offer a very simple "allocate x amount of space before
// starting our code" model of usage since this is intented to run on embedded
// targets.

#if 0
Tensor PushTensor(Arena *out, int64_t *dims, int numberDims);
Tensor CreateTensor_NoAllocate(int64_t *dims, int numberDims);
Tensor Tensor_Transpose(Tensor in, int *index, Arena *out);
#endif

void Address_Print(AddressGen *gen);
int Address_GetValue(AddressGen *gen);
bool Address_IsValid(AddressGen *gen);
void Address_Advance(AddressGen *gen);
void Address_AdvanceAxis(AddressGen *gen, int axisToAdvance);
AddressGen StartAddress(int64_t *iterationDims, int64_t *properDims,
                        int numberDims);

// ======================================
// Layers

typedef struct {
  const char *typeName;
  uint32_t outputSize;
} LayerInfo;

#include "versat_ai_operators_meta.h"

// Software implementations
void *Software_Conv(void *inputX, void *inputW, void *output, int index,
                    ConvInfo *info);
void *Software_ConvWithBias(void *inputX, void *inputW, void *inputB,
                            void *output, int index, ConvInfo *info);
void *Software_Reshape(void *data, void *shape, void *output, int index,
                       ReshapeInfo *info);
void *Software_Transpose(void *inputA, void *output, int index,
                         TransposeInfo *info);
void *Software_Add(void *inputA, void *inputB, void *output, int index,
                   AddInfo *info);
void *Software_Relu(void *inputX, void *output, int index, ReluInfo *info);
void *Software_MaxPool(void *inputX, void *output, int index,
                       MaxPoolInfo *info);
void *Software_AveragePool(void *inputX, void *output, int index,
                           AveragePoolInfo *info);
void *Software_MatMul(void *inputA, void *inputB, void *output, int index,
                      MatMulInfo *info);
void *Software_Softmax(void *inputA, void *output, int index,
                       SoftmaxInfo *info);
void *Software_BatchNormalization(void *inputX, void *scale, void *inputB,
                                  void *mean, void *var, void *output,
                                  int index, BatchNormalizationInfo *info);
void *Software_Dropout(void *input, void *out, int index, DropoutInfo *info);
void *Software_LRN(void *input, void *out, int index, LRNInfo *info);
void *Software_Gemm(void *inA, void *inB, void *inC, void *out, int index,
                    GemmInfo *info);
void *Software_Pad(void *inA, void *out, int index, PadInfo *info);
void *Software_FixPad(void *inA, void *out, int index, FixPadInfo *info);

// Accelerator implementations
void *Versat_Add(void *inputA, void *inputB, void *output, int index,
                 AddInfo *info);

void *Versat_Relu(void *inputA, void *output, int index, ReluInfo *info);

void *Versat_Reshape(void *data, void *shape, void *output, int index,
                     ReshapeInfo *info);
void *Versat_MaxPool(void *inputX, void *output, int index, MaxPoolInfo *info);
void *Versat_AveragePool(void *inputX, void *output, int index,
                         AveragePoolInfo *info);
void *Versat_Conv(void *inputX, void *inputW, void *output, int index,
                  ConvInfo *info);
void *Versat_ConvWithBias(void *inputX, void *inputW, void *inputB,
                          void *output, int index, ConvInfo *info);
void *Versat_MatMul(void *inputA, void *inputB, void *output, int index,
                    MatMulInfo *info);
void *Versat_Softmax(void *inputA, void *output, int index, SoftmaxInfo *info);
void *Versat_BatchNormalization(void *inputX, void *scale, void *inputB,
                                void *mean, void *var, void *output, int index,
                                BatchNormalizationInfo *info);
void *Versat_Dropout(void *input, void *out, int index, DropoutInfo *info);
void *Versat_LRN(void *input, void *out, int index, LRNInfo *info);
void *Versat_Gemm(void *inA, void *inB, void *inC, void *out, int index,
                  GemmInfo *info);

// ======================================
// Misc

int64_t CalculateSizeOfDim(int64_t *dim, int dims);

void AssertAlmostEqual(void *toTest, void *correctValues, int index,
                       float precision, LayerInfo *info);

float my_invsqrt(float number);

void silent_clear_cache();

void PrintTime(uint64_t start);

// ======================================
// Extra Info

typedef struct {
  int strideW;
  int strideH;

  int kernelW;
  int kernelH;

  int inputImageW;
  int inputImageH;
  int inputImageC;

  int outputImageW;
  int outputImageH;
  int outputImageC;

  int leftPadW;
  int leftPadH;
  int rightPadW;
  int rightPadH;

  int padW;
  int padH;
} ExtraInfo;

void ExtraInfo_Print(ExtraInfo e);

ExtraInfo CalculateExtraInfo_MaxPool(MaxPoolInfo *info);
ExtraInfo CalculateExtraInfo_AveragePool(AveragePoolInfo *info);
ExtraInfo CalculateExtraInfo_Conv(ConvInfo *info);

// ======================================
// WindowGen

typedef struct {
  ExtraInfo *info;
  int currentOutputC;
  int currentOutputX;
  int currentOutputY;

  int advanceX;
  int advanceY;
  int advanceC;

  bool iterateC;
  bool isNCHW; // Otherwise assume it is NHWC
} WindowGen;

typedef enum {
  PaddingRegion_TOP = (1 << 1),
  PaddingRegion_LEFT = (1 << 2),
  PaddingRegion_RIGHT = (1 << 3),
  PaddingRegion_BOTTOM = (1 << 4)
} PaddingRegion;

typedef struct {
  int inputX;
  int inputY;
  int outputX;
  int outputY;

  int startC;
  // TODO: The comment below is technically true but we might want to represent
  // inputSizeC because of groups.
  //       We might be able to push the logic of conv groups
  // NOTE: Versat cannot handle processing less than full input channels per
  // run.
  //       Otherwise we would need to store the "half sum" somewhere and
  //       add everything together at the end

  int outputC;
  int outputSizeC;

  int actualKernelW;
  int actualKernelH;

  int kernelStartW;
  int kernelStartH;

  int outputW;
  int outputH;

  PaddingRegion padding;
  bool entireWindowInsidePadding;
} AdvancedWindow;

WindowGen StartWindowGen(ExtraInfo *info, bool iterateC, bool isNCHW);
WindowGen StartAdvancedWindowGen(ExtraInfo *info, bool iterateC, bool isNCHW,
                                 int xMaxAdvance, int yMaxAdvance,
                                 int cMaxAdvance);

AdvancedWindow WindowGen_Get(WindowGen *gen);
void WindowGen_GetTruePadding(WindowGen *gen, AdvancedWindow *out);
void WindowGen_Advance(WindowGen *gen);
void WindowGen_AdvanceTruePadding(WindowGen *gen, AdvancedWindow w);

bool WindowGen_Valid(WindowGen *gen);

void AdvancedWindow_Print(AdvancedWindow window);

// ======================================
// Tensor

Tensor CreateTensor_NoAllocate(int64_t *dims, int numberDims);
int Tensor_Size(Tensor tensor);
void Tensor_Print(Tensor tensor);

// ======================================
// Math

double Cordic_log(double in);
double Cordic_exp(double exponent);
double Cordic_pow(double base, double power);

double Table_log(double in);
double Table_exp(double exponent);
double Table_pow(double base, double power);

double Taylor_log(double in);
double Taylor_exp(double exponent);
double Taylor_pow(double base, double power);

#if USE_CORDIC
#define SOFT_LOG(X) Cordic_log(X)
#define SOFT_EXP(X) Cordic_exp(X)
#define SOFT_POW(B, E) Cordic_pow(B, E)
#endif

#if USE_TABLE
#define SOFT_LOG(X) Table_log(X)
#define SOFT_EXP(X) Table_exp(X)
#define SOFT_POW(B, E) Table_pow(B, E)
#endif

#if USE_TAYLOR
#define SOFT_LOG(X) Taylor_log(X)
#define SOFT_EXP(X) Taylor_exp(X)
#define SOFT_POW(B, E) Taylor_pow(B, E)
#endif

// nocheckin: COPIED FROM ACCEL SINCE ITS USEFUL WHILE WE ARE MOVING TO FIXED
// ACCEL.
//            THE PLAN IS TO REMOVE ALL OF THESE SINCE MEMORY ALLOCATIONS CAN BE
//            PRECOMPUTED

// ======================================
// Arena stuff, which we will eventually remove since we do not want to allocate
// memory while performing inference.

static unsigned int Align8(unsigned int in) { return ((in + 7) & ~7); }

#define VERSAT_ALIGN(IN, ALIGNMENT)                                            \
  (((IN) + ((ALIGNMENT)-1)) & ~((ALIGNMENT)-1))

static void *PushBytes(Arena *arena, int size, int alignment) {
  arena->used = VERSAT_ALIGN(arena->used, alignment);

  int totalSize = Align8(size); // All allocates are 8 byte aligned. Do not
                                // worry about alignment further

  if (arena->used + size >= arena->allocated) {
    for (int i = 0; i < 5; i++) {
      versat_printf("\n\nArena overflow\n\n");
    }
  }

  void *res = (void *)(((char *)arena->mem) + arena->used);
  arena->used += size;

  return res;
}

#define PushType(ARENA, TYPE)                                                  \
  (TYPE *)PushBytes(ARENA, sizeof(TYPE), __alignof__(TYPE))
#define PushArray(ARENA, COUNT, TYPE)                                          \
  (TYPE *)PushBytes(ARENA, (COUNT) * sizeof(TYPE), __alignof__(TYPE))

typedef struct {
  unsigned int firstMarker;
  unsigned int *secondMarkerPtr;
} CanaryHeader;

static bool CheckCanary(void *memory, int line) {
  CanaryHeader *asHeader = ((CanaryHeader *)memory) - 1;

#if 1
  if (asHeader->firstMarker != 0x12345678) {
    versat_printf("Canary check failed before at line: %d value: %08x \n", line,
                  asHeader->firstMarker);
    versat_printf("HeaderPtr: %p FirstMarkerPtr: %p\n", asHeader,
                  &asHeader->firstMarker);
    return false;
  }

  if (*asHeader->secondMarkerPtr != 0x87654321) {
    versat_printf("Canary check failed after at line: %d value: %08x\n", line,
                  *asHeader->secondMarkerPtr);
    versat_printf("SecondMarkerPtr: %p\n", asHeader->secondMarkerPtr);
    return false;
  }
#endif

  return true;
}

static void *PushBytesWithCanary(Arena *arena, int size) {
  CanaryHeader *header = PushType(arena, CanaryHeader);
  void *memory = PushBytes(arena, size, 1);
  unsigned int *last = PushType(arena, unsigned int);

  header->firstMarker = 0x12345678;
  header->secondMarkerPtr = last;

  *last = 0x87654321;

  // This should never fail, right?
  if (!CheckCanary(memory, -1)) {
    versat_printf("%p %p %p\n", header, memory, last);
  }

  return memory;
}

#define PushTypeWithCanary(ARENA, TYPE)                                        \
  (TYPE *)PushBytesWithCanary(ARENA, sizeof(TYPE))
#define PushArrayWithCanary(ARENA, COUNT, TYPE)                                \
  (TYPE *)PushBytesWithCanary(ARENA, (COUNT) * sizeof(TYPE))

typedef struct {
  Arena *arena;
  int used;
} ArenaMark;

static ArenaMark MarkArena(Arena *arena) {
  ArenaMark mark = {};
  mark.arena = arena;
  mark.used = arena->used;
  return mark;
}

static void MarkPop(ArenaMark mark) { mark.arena->used = mark.used; }

// TODO: All this memory allocation is very bad. We do not want to allocate
// memory at all, and we would like to push as much memory stuff to the outside
// code. We want memory to be allocated once by the user before calling
static Tensor PushTensor(Arena *arena, int64_t *dims, int numberDims) {
  Tensor tensor = CreateTensor_NoAllocate(dims, numberDims);

  int size = 1;
  for (int i = 0; i < numberDims; i++) {
    size *= dims[i];
  }

  tensor.data = PushArrayWithCanary(arena, size, float);
  return tensor;
}

static void Tensor_CheckCanary_(Tensor in, int line) {
  CheckCanary(in.data, line);
}
#define Tensor_CheckCanary(IN) Tensor_CheckCanary_(IN, __LINE__)

static Tensor Tensor_Transpose(Tensor input, int *transposeIndex,
                               Arena *arenaOut) {
  int size = input.dims.size;
  int64_t *inDims = input.dims.data;

  int64_t outDims[MAX_DIMS] = {};

  for (int i = 0; i < size; i++) {
    int index = transposeIndex[i];
    outDims[i] = inDims[index];
  }

  Tensor res = PushTensor(arenaOut, outDims, size);

  AddressGen in = StartAddress(inDims, inDims, size);
  AddressGen out = StartAddress(outDims, outDims, size);

  for (; Address_IsValid(&in); Address_Advance(&in)) {
    int inAddr = Address_GetValue(&in);

    for (int i = 0; i < size; i++) {
      int index = transposeIndex[i];
      out.addressVars[i] = in.addressVars[index];
    }

    int outAddr = Address_GetValue(&out);

    res.data[outAddr] = input.data[inAddr];
  }

  return res;
}

static Tensor Tensor_ExtractView(Tensor input, int dimIndex, int start,
                                 int size, Arena *arenaOut) {
  AddressGen in =
      StartAddress(input.dims.data, input.dims.data, input.dims.size);

  in.offsetAddressVars[dimIndex] = start;
  in.iterationDims[dimIndex] = (int64_t)size;

  Dimensions outDims = input.dims;
  outDims.data[dimIndex] = size;

  Tensor output = PushTensor(arenaOut, outDims.data, outDims.size);
  AddressGen out = StartAddress(outDims.data, outDims.data, outDims.size);

  for (; Address_IsValid(&in); Address_Advance(&in), Address_Advance(&out)) {
    int inIndex = Address_GetValue(&in);
    int outIndex = Address_GetValue(&out);

    output.data[outIndex] = input.data[inIndex];
  }

  return output;
}

static bool PowerOf2(int val) {
  if (val == 0) {
    return false;
  }

  if ((val & (val - 1)) == 0) {
    return true;
  }

  return false;
}

typedef union {
  intptr_t i;
  float f;
} Convertor;

static intptr_t NoConvert(float f) {
  Convertor c = {};
  c.f = f;
  return c.i;
}

static void MaxPool_ProcessWindow(AdvancedWindow w, int channel, void *input,
                                  void *output, ExtraInfo extra) {
#if ACCEL_MAXPOOL
  // volatile Top_MaxpoolConfig *config = &accelConfig->Top_Maxpool;

  // int64_t *inputDims = VERSAT_MaxPoolInfo_inputDims(info);
  // int64_t *outputDims = VERSAT_MaxPoolInfo_outputDims(info);
  // int *strideDims = VERSAT_MaxPoolInfo_strideDims(info);

  int inputImageW = extra.inputImageW; // inputDims[3];
  int inputImageH = extra.inputImageH; // inputDims[2];

  int outputImageW = extra.outputImageW; // outputDims[3];
  int outputImageH = extra.outputImageH; // outputDims[2];

  int cInStart = channel * inputImageH * inputImageW;
  int cOutStart = channel * outputImageH * outputImageW;

  int stride = w.actualKernelW * w.actualKernelH;

  int strideW = extra.strideW; // strideDims[1];
  int strideH = extra.strideH; // strideDims[0];

  Final_Top_Maxpool_Features(input, w.inputX, w.inputY, cInStart,
                             w.actualKernelW, w.actualKernelH, inputImageW,
                             w.outputW, w.outputH, strideW, strideH);

  Final_Top_Maxpool_Output(output, w.outputX, w.outputY, cOutStart, w.outputW,
                           w.outputH, outputImageW, stride);

  Final_Top_Maxpool_Stride(stride);
  // config->accum.strideMinusOne = stride - 1;
  StartAccelerator();
#endif
}

static void AveragePool_ProcessWindow(AdvancedWindow w, int channel,
                                      void *input, void *output,
                                      ExtraInfo extra) {
#if ACCEL_AVERAGEPOOL
  // volatile Top_AveragePoolConfig *config = &accelConfig->Top_AveragePool;

  // int64_t *inputDims = VERSAT_MaxPoolInfo_inputDims(info);
  // int64_t *outputDims = VERSAT_MaxPoolInfo_outputDims(info);
  // int *strideDims = VERSAT_MaxPoolInfo_strideDims(info);

  int inputImageW = extra.inputImageW; // inputDims[3];
  int inputImageH = extra.inputImageH; // inputDims[2];

  int outputImageW = extra.outputImageW; // outputDims[3];
  int outputImageH = extra.outputImageH; // outputDims[2];

  int cInStart = channel * inputImageH * inputImageW;
  int cOutStart = channel * outputImageH * outputImageW;

  int stride = w.actualKernelW * w.actualKernelH;

  int strideW = extra.strideW; // strideDims[1];
  int strideH = extra.strideH; // strideDims[0];

  float *asFloat = (float *)output;
  float *correctedOutputStart = asFloat +
                                (channel * outputImageH * outputImageW) +
                                (w.outputY * outputImageW) + w.outputX;

  Final_Top_AveragePool_Features(input, w.inputX, w.inputY, cInStart,
                                 w.actualKernelW, w.actualKernelH, inputImageW,
                                 w.outputW, w.outputH, strideW, strideH);
  Final_Top_AveragePool_Output(correctedOutputStart, 0, 0, 0, w.outputW,
                               w.outputH, outputImageW, stride);

  Final_Top_AveragePool_Init(stride, NoConvert(1.0f / (float)stride));

  // config->averagePool_accum.strideMinusOne = stride - 1;
  // config->invertedDivisor.constant = NoConvert(1.0f / (float)stride);
  StartAccelerator();
#endif
}

static void ConvWithBias_ProcessWindow(ExtraInfo extra, AdvancedWindow w,
                                       void *inputX, void *inputW,
                                       void *outAddr, float *bias, int inputC,
                                       int outputC, int g, int group,
                                       int *kernelDims, int *strideDims) {
#if ACCEL_CONV
  // ProfileScope(1, "Window gen begin");

  // volatile Top_ConvConfig *config = &accelConfig->Top_Conv;

  int inputChannels = extra.inputImageC; // inputDims[1];
  int inputImageW =
      extra.inputImageW + extra.padW; // inputDims[3] + extra.padW;

  // if (info->isNHWC) {
  // inputChannels = inputDims[3];
  // inputImageW = inputDims[2] + extra.padW;
  //}

  int inputImageC = inputC;
  int outputImageW = extra.outputImageW; // outputDims[3];

  // if (info->isNHWC) {
  //   outputImageW = outputDims[2];
  // }

  int kernelW = kernelDims[1];
  int kernelH = kernelDims[0];

  int stride = w.actualKernelW * w.actualKernelH * inputImageC;
  int convChannelSize = inputImageC;

  int convStartC = 0; // We must always process the entire input channels.

  int inChannelsPerGroup = inputChannels / group;
  int groupOffset = g * inChannelsPerGroup;

  // ProfileScope(1, "Before main init function");
  Final_Top_Conv_FeaturesWeightsOutputs(
      inputX, inputW, outAddr, w.actualKernelW, w.actualKernelH,
      convChannelSize,

      w.outputH, w.outputW, w.outputSizeC,

      w.inputX, w.inputY, w.kernelStartW, w.kernelStartH, w.startC, w.outputX,
      w.outputY,

      inputImageW, inputImageC, convStartC, kernelW, kernelH,

      outputImageW, stride, outputC,

      strideDims[1], strideDims[0]);
  // ProfileScope(1, "After main init function");

  if (bias == NULL) {
    static float bias = 0.0f;
    Final_Top_Conv_Bias(&bias, 1, 1, w.outputW, w.outputH, w.actualKernelH,
                        w.actualKernelW, inputImageC);
  } else {
    Final_Top_Conv_Bias(bias + w.startC, w.outputSizeC, stride, w.outputW,
                        w.outputH, w.actualKernelH, w.actualKernelW,
                        inputImageC);
  }

  // ProfileScope(1,"Gonna start accel");
  StartAccelerator();
  // ProfileScope(1, "Window gen end");
#endif
}

#endif // VERSAT_PRIVATE_INCLUDED
