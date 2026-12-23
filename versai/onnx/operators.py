from typing import Callable
from dataclasses import dataclass, field
from copy import copy
import typing
from versai.model.utils import *

from versai.model.definitions import (
    Operation,
    OnnxAttribute,
    OnnxAttributeType,
    OnnxOperatorSpec,
    BroadcastType,
    PaddingType,
    VersatEnv,
)
from enum import Enum, auto

# TODO: I eventually want to start generating the C structs from the emitters defined here. Really cumbersome to have to match
#      the emitter code with the C code,.

# TODO: Because Onnx supports variable sized tensors, we might want to start moving the tensors shape calculations to runtime.
#      For now this is fine because most models do not have dynamic tensor shapes, but eventually need to do this.

operatorNameToSpec = {}


def AddSpec(spec):
    global operatorNameToSpec
    index = len(operatorNameToSpec)
    name = spec.name
    operatorNameToSpec[name] = spec


def ExtendShape(shapeList, dimensions):
    res = copy(shapeList)
    if len(shapeList) < dimensions:
        for i in range(dimensions - len(shapeList)):
            res = [1] + res
    return res


def BroadCastShape(op0, op1):
    if len(op0) != len(op1):
        length = max(len(op0), len(op1))
        op0 = ExtendShape(op0)
        op1 = ExtendShape(op1)

    res = []
    for a, b in zip(op0, op1):
        res.append(max(a, b))
    return res


def MakeAttrBoundedString(allowedStringValues: list[str], default: str = None):
    return OnnxAttribute(OnnxAttributeType.BOUNDED_STRING, allowedStringValues, default)


def MakeAttrBoundedInteger(allowedIntegerValues: list[int], default: int = None):
    return OnnxAttribute(
        OnnxAttributeType.BOUNDED_INTEGER, allowedIntegerValues, default
    )


def MakeAttrIntegerList(defaultValue):
    return OnnxAttribute(OnnxAttributeType.INTEGER_LIST, [], defaultValue)


def MakeAttrAxisList(defaultValue):
    return OnnxAttribute(OnnxAttributeType.AXIS_LIST, [], defaultValue)


def MakeAttrAxisPairList(defaultValue):
    return OnnxAttribute(OnnxAttributeType.AXIS_PAIR_LIST, [], defaultValue)


def MakeAttrInteger(defaultValue):
    return OnnxAttribute(OnnxAttributeType.INTEGER, [], defaultValue)


def MakeAttrFloat(defaultValue):
    return OnnxAttribute(OnnxAttributeType.FLOAT, [], defaultValue)


# Some attributes have defaults that depend on the operator (like the size of the spatial axis and such)
# This function essentially instantiates default values such that outer code does not have to check if an attributes exists or not.
def GetAttributesForOperator(op: Operation) -> dict[str, any]:
    opName = op.opName

    if opName not in operatorNameToSpec:
        return None

    opSpec = operatorNameToSpec[opName]

    # TODO: We can actually remove this and the function. All we need is to use the data that we have to figure out whether we need to use a default attribute value or a value that is contained inside the operator.

    res = {}
    for name, attrType in opSpec.attributesDict.items():
        if name in op.parsedAttributes:
            res[name] = op.parsedAttributes[name]
        else:
            if callable(attrType.defaultValue):
                print("Callable default type")
                assert False  # TODO: Need to implement this. Call the function with the operation and implement these functions to return the default value for the operation

            # For spatial axis attributes, calculate spatialAxes from output.
            if (
                attrType.attrType == OnnxAttributeType.AXIS_LIST
                or attrType.attrType == OnnxAttributeType.AXIS_PAIR_LIST
            ):
                spatialAxes = 2 * (len(op.outputDimensions[0]) - 2)
                trueDefaultValue = [attrType.defaultValue] * spatialAxes

                res[name] = trueDefaultValue
            else:
                res[name] = attrType.defaultValue

    return res


def IsOperatorRegistered(opName: str):
    return opName in operatorNameToSpec


def EmitParameterList(emitter, op: Operation):
    global operatorNameToSpec
    spec = operatorNameToSpec.get(op.opName, None)

    if not spec:
        print(
            f"Operator {op.opName} is not registered and no implementation exists for it"
        )
        print(f"Know operators: {operatorNameToSpec.keys()}")
    elif spec.emitFunction:
        return spec.emitFunction(emitter, op)
    else:
        return "{}"


def GetOperatorSpec(opName):
    global operatorNameToSpec
    return operatorNameToSpec[opName]


def OperationToFunctionName(op: Operation, useVersat: bool):
    spec = GetOperatorSpec(op.opName)

    decider = "Versat" if useVersat and spec.supportedByVersat else "Software"

    name = op.opName
    if op.opName == "Conv":
        if len(op.inputs) == 3:
            name = "ConvWithBias"

    return f"{decider}_{name}"


def OperationToLayerName(op: Operation, useVersat: bool):
    spec = GetOperatorSpec(op.opName)

    if useVersat and spec.supportedByVersat:
        return f"Versat_{op.opName}"
    else:
        return op.opName


def GetAllOperatorSpecs():
    return operatorNameToSpec


#
# ADD
#

# This must match with the result of the EmitFunction
# It must also be ordered. Any "static" info comes first and all the variable info must come last
addStructure = [
    ["maxDims", "int"],
    ["firstInputDims", ("int64_t", "maxDims")],
    ["secondInputDims", ("int64_t", "maxDims")],
    ["broadCastedShape", ("int64_t", "maxDims")],
]


def EmitAdd(emitter, op: Operation):
    maxDims = max(len(op.inputDimensions[0]), len(op.inputDimensions[1]))
    op0 = ExtendShape(op.inputDimensions[0], maxDims)
    op1 = ExtendShape(op.inputDimensions[1], maxDims)

    broadCastedShape = BroadCastShape(op0, op1)

    emitter.I32(maxDims)
    emitter.I64Array(op0, maxDims)
    emitter.I64Array(op1, maxDims)
    emitter.I64Array(broadCastedShape, maxDims)


def EmitFixedAdd(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"AddFunc_{index}"

    inputA = op.inputDimensions[0]
    inputB = op.inputDimensions[1]
    output = op.outputDimensions[0]

    if TensorSize(inputA) < TensorSize(inputB):
        inputB, inputA = inputA, inputB

    f.write(f"void* {funcName}(void* inputA,void* inputB,void* output)" + "{\n")

    f.write(" int64_t l[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(" int64_t r[] = {" + ",".join([str(x) for x in inputB]) + "};\n")
    f.write(" int64_t o[] = {" + ",".join([str(x) for x in output]) + "};\n")
    f.write(f" int maxDims = {len(output)};\n")

    f.write(
        """
  Dimensions left = CreateDimensions(l, maxDims);
  Dimensions right = CreateDimensions(r, maxDims);

  float *viewA = (float *)inputA;
  float *viewB = (float *)inputB;
  float *out = (float *)output;

  // TODO: Eventually this will depend on the size of Versat memories
  //       The bigger the more efficient we can be
  int maxLineSupported = 1024;

  AddressGen inA = StartAddress(o, l, maxDims);
  AddressGen inB = StartAddress(o, r, maxDims);
  AddressGen outGen = StartAddress(o, o, maxDims);

  int lineLength = l[maxDims - 1];
  while (Address_IsValid(&outGen)) {
    int indexA = Address_GetValue(&inA);
    int indexB = Address_GetValue(&inB);
    int indexO = Address_GetValue(&outGen);

    bool broadcastedB = (GetSize(r, maxDims, maxDims - 1) == 0);

    for (int offset = 0; offset < lineLength; offset += maxLineSupported) {
      int trueLength = MIN(maxLineSupported, lineLength - offset);

      Final_Top_Add_Linear(&viewA[indexA + offset], trueLength);
      Final_Top_Add_Broadcast(&viewB[indexB + (broadcastedB ? 0 : offset)],
                              trueLength, GetSize(r, maxDims, maxDims - 1));
      Final_Top_Add_Output(&out[indexO + offset], trueLength);

      RunAccelerator(1);
    }

    for (int i = 0; i < lineLength; i++) {
      Address_Advance(&inA);
      Address_Advance(&inB);
      Address_Advance(&outGen);
    }
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  return output;
}\n"""
    )


# opName,emitFunction,emitStructure,attributesDict,supportedByVersat,broadCastedType,floatPrecision
addSpec = OnnxOperatorSpec("Add", 0, EmitAdd, addStructure, {}, True)
addSpec.emitFixed = EmitFixedAdd
AddSpec(addSpec)

#
# RELU
#

reluStructure = [["dims", "int"], ["inputDims", ("int64_t", "dims")]]


# Before progressing, I feel like we need to divide the versat memory calculations and the code generation into two steps.
# That way we can "communicate" between operations which values have already been computed and whatnot.


def EmitRelu(emitter, op: Operation):
    emitter.I32(len(op.inputDimensions[0]))
    emitter.I64Array(op.inputDimensions[0])


def EmitFixedRelu(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"ReluFunc_{index}"

    totalSize = TensorSize(op.outputDimensions[0])

    canAvoidLoops = True
    maxSize = totalSize
    while 1:
        res = versat.SendCommand(f"get-size Top_Relu_Simple size={maxSize}")
        assert "DONE" in res

        print(f"RELU: {res}")

        if "UNFIT" in res:
            canAvoidLoops = False
            maxSize = maxSize // 2
        else:
            break

    f.write(f"void* {funcName}(void* input,void* output)" + "{\n")
    f.write(
        """  
  float *inputView = (float *)input;
  float *outputView = (float *)output;\n"""
    )

    if canAvoidLoops:
        f.write(f"  Final_Top_Relu_Simple(inputView,outputView, {maxSize});\n")
        f.write("  RunAccelerator(1);\n")
    else:
        f.write(f"  int totalSize = {totalSize};\n")
        f.write(f"  int transferSize = {maxSize};\n")
        f.write(
            """  
  for (int64_t i = 0; i < totalSize; i += transferSize) {
    versat_printf("%d\\n",i);
    int size = MIN(transferSize, totalSize - i);

    Final_Top_Relu_Simple(&inputView[i], &outputView[i], size);

    RunAccelerator(1);
  }"""
        )

    f.write(
        """
  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);
  versat_printf("Finished RELU\\n");

  return output;
}\n"""
    )


# opName,emitFunction,emitStructure,attributesDict,supportedByVersat,broadCastedType,floatPrecision
reluSpec = OnnxOperatorSpec("Relu", 1, EmitRelu, reluStructure, {}, True)
reluSpec.emitFixed = EmitFixedRelu
AddSpec(reluSpec)

#
# MAXPOOL
#

maxPoolStructure = [
    ["dims", "int"],
    ["kernelSize", "int"],
    ["strideSize", "int"],
    ["padsSize", "int"],
    ["padding", "PaddingType"],
    ["kernelDims", ("int", "kernelSize")],
    ["strideDims", ("int", "strideSize")],
    ["padsDims", ("int", "padsSize")],
    ["inputDims", ("int64_t", "dims")],
    ["outputDims", ("int64_t", "dims")],
]

maxPoolAttributes = {
    "auto_pad": MakeAttrBoundedString(
        ["NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"], "NOTSET"
    ),
    # "ceil_mode": MakeAttrInteger(0),
    # "dilations": MakeAttrAxisList(1),
    "kernel_shape": MakeAttrIntegerList(None),
    "pads": MakeAttrAxisPairList(0),
    # "storage_order": MakeAttrBoundedInteger([0, 1], 0),
    "strides": MakeAttrAxisList(1),
}


def EmitMaxPool(emitter, op: Operation):
    attr = GetAttributesForOperator(op)

    dims = len(op.inputDimensions[0])
    stride = attr["strides"]
    kernel = attr["kernel_shape"]
    pads = attr["pads"]
    padType = attr["auto_pad"]

    padAsEnum = PaddingType[padType]

    emitter.I32(dims)
    emitter.I32(len(kernel))
    emitter.I32(len(stride))
    emitter.I32(len(pads))
    emitter.I32(padAsEnum.value)
    emitter.I32Array(kernel)
    emitter.I32Array(stride)
    emitter.I32Array(pads)

    emitter.I64Array(op.inputDimensions[0])
    emitter.I64Array(op.outputDimensions[0])


def EmitFixedMaxPool(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"MaxPoolFunc_{index}"
    attr = GetAttributesForOperator(op)

    f.write(f"void* {funcName}(void *inputX, void *output)" + "{\n")

    inputA = op.inputDimensions[0]
    output = op.outputDimensions[0]

    dims = len(inputA)
    stride = attr["strides"]
    kernel = attr["kernel_shape"]
    pads = attr["pads"]
    padType = attr["auto_pad"]

    kernelSize = len(kernel)
    strideSize = len(stride)
    padsSize = len(pads)

    strideW = stride[1]
    strideH = stride[0]
    kernelW = kernel[1]
    kernelH = kernel[0]
    inputImageW = inputA[3]
    inputImageH = inputA[2]
    inputImageC = inputA[1]
    outputImageC = output[1]
    outputImageH = output[2]
    outputImageW = output[3]

    leftPadW = 0
    leftPadH = 0
    rightPadW = 0
    rightPadH = 0

    padW = 0
    padH = 0

    if padType == "NOTSET":
        if padsSize != 4:
            assert False  # Pad size is not as expected

        leftPadW = pads[1]
        leftPadH = pads[0]

        rightPadW = pads[3]
        rightPadH = pads[2]

        padW = pads[1] + pads[3]
        padH = pads[0] + pads[2]
    elif padType == "SAME_LOWER" or padType == "SAME_UPPER":
        padW = max(0, (outputImageW - 1) * strideW + kernelW - inputImageW)
        padH = max(0, (outputImageH - 1) * strideH + kernelH - inputImageH)

        halfW = padW // 2
        halfH = padH // 2

        leftPadW = halfW
        rightPadW = halfW
        leftPadH = halfH
        rightPadH = halfH

        if padW % 2 == 1:
            if padType == "SAME_LOWER":
                leftPadW += 1
            else:
                rightPadW += 1

        if padH % 2 == 1:
            if padType == "SAME_LOWER":
                leftPadH += 1
            else:
                rightPadH += 1

    # This is what we want to maximize
    attemptW = inputImageW
    attemptH = inputImageH
    if 1:

        while 1:
            res = versat.SendCommand(f"get-size Top_Maxpool_All sizeW={attemptW} sizeH={attemptH} kernelW={kernelW} kernelH={kernelH} imageWidth={inputImageW} strideW={strideW} strideH={strideH} outputImageW={outputImageW} inStartX=0 inStartY=0 inStartC=0 outStartX=0 outStartY=0 outStartC=0")
            assert "DONE" in res

            if "UNFIT" in res:
                if attemptH != 1:
                    attemptH -= 1
                if attemptH == 1:
                    attemptW -= 1
            else:
                break

    f.write(f"""
    for(int outC = 0; outC < {outputImageC}; outC++){{
        int inCSize = outC * {inputImageW * inputImageH};
        int outCSize = outC * {outputImageW * outputImageH};
        Final_Top_Maxpool_All(inputX,output,0,0,inCSize,{kernelW},{kernelH},{inputImageW},{attemptW},{attemptH},{strideW},{strideH},0,0,outCSize,{outputImageW});
        RunAccelerator(1);
    }}

    VERSAT_DisableReadsAndWrites();
    RunAccelerator(2);
    return output;
}}\n
        """)

    if 0:
        f.write("  ExtraInfo extra = {")
        f.write(
            f"{strideW},{strideH},{kernelW},{kernelH},{inputImageW},{inputImageH},{inputImageC},"
        )
        f.write(f"{outputImageW},{outputImageH},{outputImageC},")
        f.write(f"{leftPadW},{leftPadH},{rightPadW},{rightPadH},{padW},{padH}")
        f.write("};\n")

        f.write("  int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
        f.write(
            """
      int channels = inputDims[1];

      // MaxPool is currently using NCHW. We iterate by channels since there is no
      // gain in passing a window that spans channels.

      // For MaxPool using NHWC the approach might be different.
      // We might want to use windows that span channels
      for (int c = 0; c < channels; c++) {
        WindowGen genInst = StartWindowGen(&extra, false, false);
        WindowGen *gen = &genInst;

        for (; WindowGen_Valid(gen); WindowGen_Advance(gen)) {
          AdvancedWindow w = WindowGen_Get(gen);
          MaxPool_ProcessWindow(w, c, inputX, output, extra);
        }
      }

      VERSAT_DisableReadsAndWrites();
      RunAccelerator(2);
      return output;
    }\n"""
        )


MaxPoolSpec = OnnxOperatorSpec(
    "MaxPool",
    2,
    EmitMaxPool,
    maxPoolStructure,
    maxPoolAttributes,
    True,
    BroadcastType.NO_BROADCAST,
    0.001,
)
MaxPoolSpec.emitFixed = EmitFixedMaxPool
AddSpec(MaxPoolSpec)

#
# AVERAGEPOOL
#

averagePoolAttributes = {
    "auto_pad": MakeAttrBoundedString(
        ["NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"], "NOTSET"
    ),
    # "ceil_mode": MakeAttrInteger(0),
    # "dilations": MakeAttrAxisList(1),
    "kernel_shape": MakeAttrIntegerList(None),
    "pads": MakeAttrAxisPairList(0),
    # "storage_order": MakeAttrBoundedInteger([0, 1], 0),
    "strides": MakeAttrAxisList(1),
}


def EmitFixedAveragePool(
    f: typing.TextIO, versat: VersatEnv, index: int, op: Operation
):
    funcName = f"AveragePoolFunc_{index}"
    attr = GetAttributesForOperator(op)

    f.write(f"void* {funcName}(void *inputX, void *output)" + "{\n")

    inputA = op.inputDimensions[0]
    output = op.outputDimensions[0]

    dims = len(inputA)
    stride = attr["strides"]
    kernel = attr["kernel_shape"]
    pads = attr["pads"]
    padType = attr["auto_pad"]

    kernelSize = len(kernel)
    strideSize = len(stride)
    padsSize = len(pads)

    strideW = stride[1]
    strideH = stride[0]
    kernelW = kernel[1]
    kernelH = kernel[0]
    inputImageW = inputA[3]
    inputImageH = inputA[2]
    inputImageC = inputA[1]
    outputImageC = output[1]
    outputImageH = output[2]
    outputImageW = output[3]

    leftPadW = 0
    leftPadH = 0
    rightPadW = 0
    rightPadH = 0

    padW = 0
    padH = 0

    if padType == "NOTSET":
        if padsSize != 4:
            assert False  # Pad size is not as expected

        leftPadW = pads[1]
        leftPadH = pads[0]

        rightPadW = pads[3]
        rightPadH = pads[2]

        padW = pads[1] + pads[3]
        padH = pads[0] + pads[2]
    elif padType == "SAME_LOWER" or padType == "SAME_UPPER":
        padW = max(0, (outputImageW - 1) * strideW + kernelW - inputImageW)
        padH = max(0, (outputImageH - 1) * strideH + kernelH - inputImageH)

        halfW = padW // 2
        halfH = padH // 2

        leftPadW = halfW
        rightPadW = halfW
        leftPadH = halfH
        rightPadH = halfH

        if padW % 2 == 1:
            if padType == "SAME_LOWER":
                leftPadW += 1
            else:
                rightPadW += 1

        if padH % 2 == 1:
            if padType == "SAME_LOWER":
                leftPadH += 1
            else:
                rightPadH += 1

    f.write("  ExtraInfo extra = {")
    f.write(
        f"{strideW},{strideH},{kernelW},{kernelH},{inputImageW},{inputImageH},{inputImageC},"
    )
    f.write(f"{outputImageW},{outputImageH},{outputImageC},")
    f.write(f"{leftPadW},{leftPadH},{rightPadW},{rightPadH},{padW},{padH}")
    f.write("};\n")

    f.write("  int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(
        """
  int channels = inputDims[1];

  // AveragePool is currently using NCHW. We iterate by channels since there is no
  // gain in passing a window that spans channels.

  // For AveragePool using NHWC the approach might be different.
  // We might want to use windows that span channels
  for (int c = 0; c < channels; c++) {
    WindowGen genInst = StartWindowGen(&extra, false, false);
    WindowGen *gen = &genInst;

    for (; WindowGen_Valid(gen); WindowGen_Advance(gen)) {
      AdvancedWindow w = WindowGen_Get(gen);
      AveragePool_ProcessWindow(w, c, inputX, output, extra);
    }
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);
  return output;
}\n"""
    )


averagePoolSpec = OnnxOperatorSpec(
    "AveragePool", 3, EmitMaxPool, maxPoolStructure, averagePoolAttributes, True
)
averagePoolSpec.emitFixed = EmitFixedAveragePool
AddSpec(averagePoolSpec)

#
# CONV
#

convAttributes = {
    "auto_pad": MakeAttrBoundedString(
        ["NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"], "NOTSET"
    ),
    "dilations": MakeAttrAxisList(1),
    "group": MakeAttrInteger(1),
    "kernel_shape": MakeAttrIntegerList(None),
    "pads": MakeAttrAxisPairList(0),
    "strides": MakeAttrAxisList(1),
    "isNHWC": MakeAttrInteger(0),
}

convStructure = [
    ["dims", "int"],
    ["group", "int"],
    ["featureMaps", "int"],
    ["kernelSize", "int"],
    ["strideSize", "int"],
    ["dilationsSize", "int"],
    ["padsSize", "int"],
    ["isNHWC", "int"],
    ["padding", "PaddingType"],
    ["kernelDims", ("int", "kernelSize")],
    ["strideDims", ("int", "strideSize")],
    ["dilationsDims", ("int", "dilationsSize")],
    ["padsDims", ("int", "padsSize")],
    ["inputDims", ("int64_t", "dims")],
    ["outputDims", ("int64_t", "dims")],
]


def EmitConv(emitter, op: Operation):
    attr = GetAttributesForOperator(op)

    d = op.inputDimensions[0]
    dims = len(d)
    kernel = attr["kernel_shape"]
    stride = attr["strides"]
    dilations = attr["dilations"]
    pads = attr["pads"]
    group = attr["group"]
    padType = attr["auto_pad"]
    isNHWC = attr["isNHWC"]

    padAsEnum = PaddingType[padType]
    featureMaps = op.inputDimensions[1][0]

    emitter.I32(dims)
    emitter.I32(group)
    emitter.I32(featureMaps)
    emitter.I32(len(kernel))
    emitter.I32(len(stride))
    emitter.I32(len(dilations))
    emitter.I32(len(pads))
    emitter.I32(1 if isNHWC else 0)
    emitter.I32(padAsEnum.value)

    emitter.I32Array(kernel)
    emitter.I32Array(stride)
    emitter.I32Array(dilations)
    emitter.I32Array(pads)
    emitter.I64Array(d)
    emitter.I64Array(op.outputDimensions[0])


def EmitFixedConv(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"ConvFunc_{index}"

    attr = GetAttributesForOperator(op)
    inputA = op.inputDimensions[0]
    output = op.outputDimensions[0]

    hasBias = False
    if len(op.inputDimensions) > 2:
        hasBias = True

    d = op.inputDimensions[0]
    dims = len(d)
    kernel = attr["kernel_shape"]
    stride = attr["strides"]
    dilations = attr["dilations"]
    pads = attr["pads"]
    group = attr["group"]
    padType = attr["auto_pad"]
    isNHWC = attr["isNHWC"]

    kernelSize = len(kernel)
    strideSize = len(stride)
    padsSize = len(pads)

    strideW = stride[1]
    strideH = stride[0]
    kernelW = kernel[1]
    kernelH = kernel[0]
    inputImageW = inputA[3]
    inputImageH = inputA[2]
    inputImageC = inputA[1]
    if isNHWC:
        inputImageC = inputDims[3]
        inputImageH = inputDims[1]
        inputImageW = inputDims[2]

    outputImageC = output[1]
    outputImageH = output[2]
    outputImageW = output[3]

    if isNHWC:
        outputImageC = outputDims[3]
        outputImageH = outputDims[1]
        outputImageW = outputDims[2]

    leftPadW = 0
    leftPadH = 0
    rightPadW = 0
    rightPadH = 0

    padW = 0
    padH = 0

    if padType == "NOTSET":
        if padsSize != 4:
            assert False  # Pad size is not as expected

        leftPadW = pads[1]
        leftPadH = pads[0]

        rightPadW = pads[3]
        rightPadH = pads[2]

        padW = pads[1] + pads[3]
        padH = pads[0] + pads[2]
    elif padType == "SAME_LOWER" or padType == "SAME_UPPER":
        padW = max(0, (outputImageW - 1) * strideW + kernelW - inputImageW)
        padH = max(0, (outputImageH - 1) * strideH + kernelH - inputImageH)

        halfW = padW // 2
        halfH = padH // 2

        leftPadW = halfW
        rightPadW = halfW
        leftPadH = halfH
        rightPadH = halfH

        if padW % 2 == 1:
            if padType == "SAME_LOWER":
                leftPadW += 1
            else:
                rightPadW += 1

        if padH % 2 == 1:
            if padType == "SAME_LOWER":
                leftPadH += 1
            else:
                rightPadH += 1

    extraDecl = "  ExtraInfo extra = {"
    extraDecl += f"{strideW},{strideH},{kernelW},{kernelH},{inputImageW},{inputImageH},{inputImageC},"
    extraDecl += f"{outputImageW},{outputImageH},{outputImageC},"
    extraDecl += f"{leftPadW},{leftPadH},{rightPadW},{rightPadH},{padW},{padH}"
    extraDecl += "};\n"

    if not hasBias:
        f.write(
            f"void* {funcName}_temp(void *inputX, void *inputW, void *inputB,void *output)"
            + "{\n"
        )
    else:
        f.write(
            f"void* {funcName}(void *inputX, void *inputW, void *inputB,void *output)"
            + "{\n"
        )

    f.write("  int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write("  int64_t outputDims[] = {" + ",".join([str(x) for x in output]) + "};\n")
    f.write("  int kernelDims[] = {" + ",".join([str(x) for x in kernel]) + "};\n")
    f.write("  int strideDims[] = {" + ",".join([str(x) for x in stride]) + "};\n")
    f.write("  int padsDims[] = {" + ",".join([str(x) for x in pads]) + "};\n")

    f.write(f"  int isNHWC = {isNHWC};\n")
    f.write(f"  int group = {group};\n")

    f.write(
        """  
  ArenaMark outerMark = MarkArena(arena);

  // ActivateMergedAccelerator(MergeType_Top_Conv);

  ProfileScope(0, "After merge activate");

  int batches = inputDims[0];
  int inputChannels = inputDims[1];
  int inputImageH = inputDims[2];
  int inputImageW = inputDims[3];

  if (isNHWC) {
    inputChannels = inputDims[3];
    inputImageH = inputDims[1];
    inputImageW = inputDims[2];
  }

  int outputChannels = outputDims[1];
  int outputImageH = outputDims[2];
  int outputImageW = outputDims[3];

  if (isNHWC) {
    outputChannels = outputDims[3];
    outputImageH = outputDims[1];
    outputImageW = outputDims[2];
  }

  int inputSize = inputImageW * inputImageH * inputChannels;
  int outputSize = outputImageW * outputImageH * outputChannels;

  Tensor fullOutput = PushTensor(arena, outputDims, 4);
  float *properOutput = fullOutput.data;

  // For group == 1 we can just write directly
  if (isNHWC && group == 1) {
    properOutput = (float *)output;
  }

  int kernelW = kernelDims[1];
  int kernelH = kernelDims[0];

  VersatVarSpec outputCSpec = {1, outputChannels, 0};
  VersatVarSpec outputWSpec = {1, outputImageW, 1};
  VersatVarSpec outputHSpec = {1, outputImageH, 2};

  // We calculate size based the size of the kernel, the amount of input
  // channels and the value of the outputs.
  int bytesUsed = Final_Top_Conv_FeaturesWeightsOutputs_Size(
      kernelW, kernelH, inputChannels, &outputHSpec, &outputWSpec,
      &outputCSpec);

  ProfileScope(0, "After size calculations");

  Tensor inputTensor = CreateTensor_NoAllocate(inputDims, 4);
  inputTensor.data = inputX;

  // Currently we divide on batches but for small convolutions we might need to
  // be able to support this.
  for (int batch = 0; batch < batches; batch++) {
    ProfileScope(0, "Start batch loop");

    ArenaMark mark = MarkArena(arena);

    // TODO: This technically depends on batch because we have group related
    // operations that change these values.
    // If we remove them we can then push this outside the loop
    """
    )

    f.write(extraDecl)

    f.write(
        """
    float *inputView = (float *)inputX;
    inputView += batch * inputSize;

    ProfileScope(0, "After calculate extra info");

    int64_t imageWithPadH = inputImageH + extra.padH;
    int64_t imageWithPadW = inputImageW + extra.padW;

    int64_t NHWCDims[] = {batches, imageWithPadH, imageWithPadW, inputChannels};

    Tensor tempInputTensor = {};
    float *tempInput = NULL;
    if (isNHWC) {
      tempInputTensor = CreateTensor_NoAllocate(NHWCDims, 4);
      tempInputTensor.data = inputView;
      tempInput = tempInputTensor.data;
    } else {
      tempInputTensor = PushTensor(arena, NHWCDims, 4);
      tempInput = tempInputTensor.data;
    }

    int kernelSmallSize = kernelDims[1] * kernelDims[0];

    ProfileScope(0, "After tensor pushes");

    int totalInputImageH = inputImageH + extra.rightPadH;
    int totalInputImageW = inputImageW + extra.rightPadW;

    if (isNHWC) {
      tempInput = inputView;
    } else {
      // Convert NCHW to NHWC while also adding padding if needed.
      ProfileScope(0, "Before NCHW conversion");
      for (int y = -extra.leftPadH; y < totalInputImageH; y++) {
        for (int x = -extra.leftPadW; x < totalInputImageW; x++) {
          for (int c = 0; c < inputChannels; c++) {
            int NCHW_Index =
                c * (inputImageH * inputImageW) + y * inputImageW + x;
            int NHWC_Index =
                (y + extra.leftPadH) * (imageWithPadW * inputChannels) +
                (x + extra.leftPadW) * inputChannels + c;

            if (y < 0 || y >= inputImageH) {
              tempInput[NHWC_Index] = 0.0f;
              continue;
            }
            if (x < 0 || x >= inputImageW) {
              tempInput[NHWC_Index] = 0.0f;
              continue;
            }

            tempInput[NHWC_Index] = inputView[NCHW_Index];
          }
        }
      }
      ProfileScope(0, "After NCHW conversion");
    }

    int outChannelsPerGroup = outputChannels / group;

    // TODO: Changing extra is kinda "problematic". We are doing a bunch of
    // stuff that might not be needed anymore.
    //       It might be possible to just push this logic to Versat and let it
    //       handle it.
    extra.inputImageC /= group;
    extra.outputImageC /= group;

    int index = 0;
    for (int g = 0; g < group; g++) {
      int inputC = extra.inputImageC;
      int outputC = extra.outputImageC;

      // We extract the input associated to the current group since Versat
      // cannot handle any more loops. For group == 1 we do not need to do this.
      Tensor extracted = {};
      float *properInput = tempInputTensor.data;

      if (group != 1 || !isNHWC) {
        extracted =
            Tensor_ExtractView(tempInputTensor, 3, g * inputC, inputC, arena);
        properInput = extracted.data;
      }

      WindowGen genInst =
          StartAdvancedWindowGen(&extra, true, false, outputWSpec.value,
                                 outputHSpec.value, outputCSpec.value);
      WindowGen *gen = &genInst;

      // We extract the bias input.
      float *trueBias = (float *)inputB;
      if (trueBias != NULL) {
        trueBias += (g * extra.outputImageC);
      }

#if 1
      ProfileScope(0, "Before window gen");
      int amountOfWindows = 0;
      AdvancedWindow w = {};
      for (; WindowGen_Valid(gen); WindowGen_AdvanceTruePadding(gen, w)) {
        WindowGen_GetTruePadding(gen, &w);
        amountOfWindows += 1;

        ConvWithBias_ProcessWindow(
            extra, w, properInput,
            ((float *)inputW) +
                g * (kernelSmallSize * (outputChannels / group) *
                     (inputChannels / group)),
            &properOutput[index], trueBias, inputC, outputC, g, group,kernelDims,strideDims);
      }
#endif

      index += outChannelsPerGroup * outputImageH * outputImageW;

      if (group != 1 || !isNHWC) {
        Tensor_CheckCanary(extracted);
      }
    }

    MarkPop(mark);
    ProfileScope(0, "End of batch function");
  }

  // For group == 1 we can just write directly
  if (!isNHWC || group != 1) {
    Tensor_CheckCanary(fullOutput);
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  versat_clearCache(NULL, 0);

  float *outputView = (float *)output;

#if 1
  // Convert back into NCHW if using groups
  if (!isNHWC) {
    int cOutSize = outputChannels / group;
    int totalSizePerGroup = cOutSize * outputImageH * outputImageW;

    int index = 0;
    for (int g = 0; g < group; g++) {
      float *groupData = fullOutput.data + (totalSizePerGroup * g);

      for (int c = 0; c < cOutSize; c++) {
        for (int y = 0; y < outputImageH; y++) {
          for (int x = 0; x < outputImageW; x++) {
            int NHWC_Index = y * (cOutSize * outputImageW) + x * cOutSize + c;
            int outIndex = index;

            outputView[outIndex] = groupData[NHWC_Index];
            index += 1;
          }
        }
      }
    }
  } else if (group != 1) {
    int cOutSize = outputChannels / group;
    int totalSizePerGroup = cOutSize * outputImageH * outputImageW;

    int index = 0;
    for (int g = 0; g < group; g++) {
      float *groupData = fullOutput.data + (totalSizePerGroup * g);

      for (int y = 0; y < outputImageH; y++) {
        for (int x = 0; x < outputImageW; x++) {
          for (int c = 0; c < cOutSize; c++) {
            int NHWC_Index = y * (cOutSize * outputImageW) + x * cOutSize + c;
            int outIndex = y * (outputImageW * outputChannels) +
                           x * outputChannels + c + (g * cOutSize);

            outputView[outIndex] = groupData[NHWC_Index];
            index += 1;
          }
        }
      }
    }
  }
#endif

  MarkPop(outerMark);

  ProfileScope(0, "End Of Conv");

  return output;
}\n"""
    )

    if not hasBias:
        f.write(
            f"""void* {funcName}(void *inputX, void *inputW,void *output){{
    return {funcName}_temp(inputX,inputW,0,output);
    }}\n"""
        )


convSpec = OnnxOperatorSpec("Conv", 4, EmitConv, convStructure, convAttributes, True)
convSpec.emitFixed = EmitFixedConv
AddSpec(convSpec)

#
# RESHAPE
#

reshapeStructure = [
    ["numberInputDims", "int"],
    ["numberShapeDims", "int"],
    ["inputDims", ("int64_t", "numberInputDims")],
]


def EmitReshape(emitter, op: Operation):
    op0 = op.inputDimensions[0]
    dimIn = len(op.inputDimensions[0])
    dimOut = op.inputDimensions[1][0]

    emitter.I32(dimIn)
    emitter.I32(dimOut)
    emitter.I64Array(op0)


def EmitFixedReshape(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"ReshapeFunc_{index}"

    inputA = op.inputDimensions[0]
    inputB = op.inputDimensions[1]
    output = op.outputDimensions[0]

    f.write(f"void* {funcName}(void* data,void* shape,void* output)" + "{\n")

    f.write(" int64_t dims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(f" int size = {TensorSize(output)};\n")

    f.write(
        """
  if (data == shape) {
    return data;
  }

  float *inView = (float *)data;
  float *outView = (float *)output;

  for (int i = 0; i < size; i++) {
    outView[i] = inView[i];
  }

  return data;
}\n"""
    )


reshapeSpec = OnnxOperatorSpec("Reshape", 5, EmitReshape, reshapeStructure, {}, True)
reshapeSpec.emitFixed = EmitFixedReshape
AddSpec(reshapeSpec)

#
# MATMUL
#

matMulStructure = [
    ["isBTransposed", "int"],
    ["numberInputADims", "int"],
    ["numberInputBDims", "int"],
    ["numberOutputDims", "int"],
    ["inputADims", ["int64_t", "numberInputADims"]],
    ["inputBDims", ["int64_t", "numberInputBDims"]],
    ["outputDims", ["int64_t", "numberOutputDims"]],
]

matMulAttributes = {
    "isBTransposed": MakeAttrInteger(0),
}


def EmitMatMul(emitter, op: Operation):
    attr = GetAttributesForOperator(op)

    isBTransposed = attr["isBTransposed"]

    op0 = op.inputDimensions[0]
    op1 = op.inputDimensions[1]
    res = op.outputDimensions[0]

    emitter.I32(isBTransposed)

    emitter.I32(len(op0))
    emitter.I32(len(op1))
    emitter.I32(len(res))

    emitter.I64Array(op0)
    emitter.I64Array(op1)
    emitter.I64Array(res)


def EmitFixedMatMul(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    attr = GetAttributesForOperator(op)

    isBTransposed = attr["isBTransposed"]

    funcName = f"MatMulFunc_{index}"

    inputA = op.inputDimensions[0]
    inputB = op.inputDimensions[1]
    output = op.outputDimensions[0]

    f.write(f"void* {funcName}(void* inputA,void* inputB,void* output)" + "{\n")

    f.write(" int64_t inputADims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(" int64_t inputBDims[] = {" + ",".join([str(x) for x in inputB]) + "};\n")
    f.write(" int64_t outputDims[] = {" + ",".join([str(x) for x in output]) + "};\n")

    f.write(f" int numberInputADims = {len(inputA)};\n")
    f.write(f" int numberInputBDims = {len(inputB)};\n")
    f.write(f" int numberOutputDims = {len(output)};\n")
    f.write(f" int isBTransposed = {isBTransposed};\n")

    f.write(
        """
  ArenaMark outerMark = MarkArena(arena);

  // ActivateMergedAccelerator(MergeType_Top_MatMul);
  // volatile Top_MatMulConfig *config = &accelConfig->Top_MatMul;

  float *viewA = (float *)inputA;
  float *viewB = (float *)inputB;
  float *viewOut = (float *)output;

  // TODO: The names are kinda wrong. AH and AW are "technically" swapped in
  // name only.
  int AS = numberInputADims;
  int AH;
  int AW;
  if (AS == 1) {
    AH = 1;
    AW = inputADims[0];
  } else {
    AH = inputADims[AS - 2];
    AW = inputADims[AS - 1];
  }

  int BS = numberInputBDims;
  int BH;
  int BW;
  if (BS == 1) {
    BH = 1;
    BW = inputBDims[0];
  } else {
    BH = inputBDims[BS - 2];
    BW = inputBDims[BS - 1];
  }

#if 0
  if (isBTransposed) {
    int temp = BW;
    BW = BH;
    BH = temp;
  }
#endif

  int totalBSize = BH * BW;
  float *tempB = viewB;

  if (!isBTransposed) {
    tempB = PushArray(arena, totalBSize, float);
  }

  int OS = numberOutputDims;
  int OH;
  int OW;
  if (OS == 1) {
    OH = 1;
    OW = outputDims[0];
  } else {
    OH = outputDims[OS - 2];
    OW = outputDims[OS - 1];
  }

  Dimensions dimA = CreateDimensions(inputADims, numberInputADims);
  Dimensions dimB = CreateDimensions(inputBDims, numberInputBDims);
  Dimensions dimO = CreateDimensions(outputDims, numberOutputDims);

  if (dimA.size == 1) {
    Dimensions_PrependInPlace(&dimA, 1);
  }
  if (dimB.size == 1) {
    Dimensions_PrependInPlace(&dimB, 1);
  }
  if (dimO.size == 1) {
    Dimensions_PrependInPlace(&dimO, 1);
  }

  // NOTE: All this stuff is to handle the upper dims. (3 or more)
  //       For 2 dims the address loop never triggers.
  int dimsToPreserve = 2;
  int dimsToIterateA = MAX(0, dimA.size - dimsToPreserve);
  int dimsToIterateB = MAX(0, dimB.size - dimsToPreserve);
  int dimsToIterateO = MAX(0, dimO.size - dimsToPreserve);

  AddressGen addrA = StartAddressFromDims(dimA, dimsToIterateA);
  AddressGen addrB = StartAddressFromDims(dimB, dimsToIterateB);
  AddressGen addrO = StartAddressFromDims(dimO, dimsToIterateO);

  VersatVarSpec lineSpec = {1, OW, 0};
  Final_Top_MatMul_Simple_Size(AW, &lineSpec);

  while (Address_IsValid(&addrA) || Address_IsValid(&addrB) ||
         Address_IsValid(&addrO)) {
    if (!Address_IsValid(&addrA)) {
      Address_Restart(&addrA);
    }
    if (!Address_IsValid(&addrB)) {
      Address_Restart(&addrB);
    }
    if (!Address_IsValid(&addrO)) {
      Address_Restart(&addrO);
    }

    int valA = Address_GetValue(&addrA);
    int valB = Address_GetValue(&addrB);
    int valO = Address_GetValue(&addrO);

    EndAccelerator();
    float *dataSource = tempB;
    if (!isBTransposed) {
      for (int y = 0; y < BH; y++) {
        for (int x = 0; x < BW; x++) {
          // Transposing B
          tempB[x * BH + y] = viewB[y * BW + x + valB];
        }
      }
    }
    if (isBTransposed) {
      dataSource = viewB; //&tempB[valB * BH];
    }

    silent_clear_cache();

    int rightLinesToProcess = 24;
    for (int y = 0; y < OH; y++) {
      for (int x = 0; x < OW; x += rightLinesToProcess) {
        int trueLines = MIN(rightLinesToProcess, OW - x);

        float *lineAStart = &viewA[y * AW + valA];
        float *lineBStart = &dataSource[x * AW];

        float *out = &viewOut[y * OW + x + valO];

        Final_Top_MatMul_Simple(lineAStart, lineBStart, AW, trueLines);
        Final_Top_MatMul_Output(out, trueLines, AW);
        Final_Top_MatMul_Stride(AW);

        // config->myAccum.strideMinusOne = AW - 1;

        StartAccelerator();
      }
    }

    Address_Advance(&addrA);
    Address_Advance(&addrB);
    Address_Advance(&addrO);
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  MarkPop(outerMark);

  return output;
}
"""
    )


matmulSpec = OnnxOperatorSpec(
    "MatMul", 6, EmitMatMul, matMulStructure, matMulAttributes, True
)
matmulSpec.emitFixed = EmitFixedMatMul
AddSpec(matmulSpec)

#
# SOFTMAX
#

softmaxAttributes = {"axis": MakeAttrInteger(-1)}

softmaxStructure = [
    ["numberInputDims", "int"],
    ["axis", "int"],
    ["inputDims", ["int64_t", "numberInputDims"]],
]


def EmitSoftmax(emitter, op: Operation):
    attr = GetAttributesForOperator(op)

    dims = len(op.inputDimensions[0])
    axis = attr["axis"]

    emitter.I32(dims)
    emitter.I32(axis)
    emitter.I64Array(op.inputDimensions[0])


def EmitFixedSoftmax(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"SoftmaxFunc_{index}"

    f.write(f"void* {funcName}(void* input,void* output)" + "{\n")

    inputA = op.inputDimensions[0]
    attr = GetAttributesForOperator(op)

    dims = len(op.inputDimensions[0])
    axis = attr["axis"]

    if axis < 0:
        axis += dims

    f.write(" int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(f" int numberInputDims = {dims};\n")
    f.write(f" int axis = {axis};\n")

    f.write(
        """
  float *view = (float *)input;
  float *out = (float *)output;

  ResetAccelerator();

  Final_Top_Exp_LoadExp(expTable, EXP_TABLE_SIZE);
  Final_Top_Exp_LoadFrac(expMantissaTable, EXP_MANTISSA_TABLE_SIZE);

  int64_t size = CalculateSizeOfDim(inputDims, numberInputDims);
  int increment = MIN(size,256);

  AddressGen testInst =
      StartAddress(inputDims, inputDims, numberInputDims);
  AddressGen *test = &testInst;

  int kernelSize = numberInputDims - axis;

  for (int i = 0; i < size; i += increment) {
    int transferSize = MIN(size - i, increment);

    Final_Top_Exp_Simple(&view[i], &out[i], transferSize);
    RunAccelerator(1);
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  silent_clear_cache();

  int maxIndex = 0;
  for (; Address_IsValid(test); Address_AdvanceAxis(test, axis - 1)) {
    int kernelDims[MAX_DIMS] = {};
    for (int i = 0; i < kernelSize; i++) {
      kernelDims[i] = inputDims[i + axis];
    }

    float sum = 0.0f;

    KernelGen genInst = StartKernel(test, kernelDims, kernelSize);
    KernelGen *gen = &genInst;
    for (; Kernel_IsValid(gen); Kernel_Advance(gen)) {
      int index = Kernel_GetValue(gen);

      maxIndex = MAX(index, maxIndex);

      sum += out[index];
    }

    float invSum = 1.0 / sum;

    genInst = StartKernel(test, kernelDims, kernelSize);
    for (; Kernel_IsValid(gen); Kernel_Advance(gen)) {
      int index = Kernel_GetValue(gen);

      maxIndex = MAX(index, maxIndex);

      out[index] = out[index] * invSum;
    }
  }

  return output;
}\n"""
    )


softmaxSpec = OnnxOperatorSpec(
    "Softmax", 7, EmitSoftmax, softmaxStructure, softmaxAttributes, True
)
softmaxSpec.emitFixed = EmitFixedSoftmax
AddSpec(softmaxSpec)

#
# Transpose
#

transposeAttributes = {
    "perm": MakeAttrIntegerList(
        lambda x: x
    )  # TODO: Implement this when needed. Basically receive an Operation and return the default value
}

transposeStructure = [
    ["numberInputDims", "int"],
    ["permSize", "int"],
    ["inputDims", ["int64_t", "numberInputDims"]],
    ["perm", ["int64_t", "permSize"]],
]


def EmitTranspose(emitter, op: Operation):
    dims = len(op.inputDimensions[0])
    attr = GetAttributesForOperator(op)
    perm = attr["perm"]

    emitter.I32(dims)
    emitter.I32(len(perm))
    emitter.I64Array(op.inputDimensions[0])
    emitter.I64Array(perm)


transposeSpec = OnnxOperatorSpec(
    "Transpose", 8, EmitTranspose, transposeStructure, transposeAttributes, False
)
AddSpec(transposeSpec)

#
# BATCHNORM
#

batchNormalizationAttributes = {
    "epsilon": MakeAttrFloat(1e-5),
    "momentum": MakeAttrFloat(0.9),
    "training_mode": MakeAttrInteger(0),
}

batchNormalizationStructure = [
    ["numberInputDims", "int"],
    ["epsilon", "float"],
    ["momentum", "float"],
    ["inputDims", ["int64_t", "numberInputDims"]],
]


def EmitBatchNormalization(emitter, op: Operation):
    dims = len(op.inputDimensions[0])

    attr = GetAttributesForOperator(op)
    epsilon = attr["epsilon"]
    momentum = attr["momentum"]

    emitter.I32(dims)
    emitter.F32(epsilon)
    emitter.F32(momentum)
    emitter.I64Array(op.inputDimensions[0])


def EmitFixedBatchNorm(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"BatchNormalizationFunc_{index}"

    f.write(
        f"void* {funcName}(void *inputX, void *scale, void *inputB,void *mean, void *var, void *output)"
        + "{\n"
    )

    inputA = op.inputDimensions[0]
    attr = GetAttributesForOperator(op)
    dims = len(op.inputDimensions[0])
    epsilon = attr["epsilon"]

    f.write(" int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(f" int numberInputDims = {dims};\n")
    f.write(f" float epsilon = {epsilon};\n")

    f.write(
        """
  ArenaMark outerMark = MarkArena(arena);

  float *x = (float *)inputX;
  float *s = (float *)scale;
  float *b = (float *)inputB;
  float *m = (float *)mean;
  float *v = (float *)var;
  float *o = (float *)output;

  Dimensions dim = CreateDimensions(inputDims, numberInputDims);

  if (dim.size <= 1) {
    Dimensions_AppendInPlace(&dim, 1);
  }

  int totalC = dim.data[1];

  float *A = PushArray(arena, totalC, float);
  float *B = PushArray(arena, totalC, float);
  for (int c = 0; c < totalC; c++) {
    float inv = my_invsqrt(v[c] + epsilon);
    A[c] = s[c] * inv;
    B[c] = (-m[c] * inv) * s[c] + b[c];
  }

  AddressGen addrInst = StartAddressFromDims(dim, 2);
  AddressGen *addr = &addrInst;

  // TODO: We probably can also do this using the Kernel stuff.
  //       But I kinda want a better interface when using kernel stuff.
  Dimensions leftover = Dimensions_Cut_GetRight(dim, 2);
  int size = Dimensions_TotalSize(leftover);

  VersatVarSpec sizeSpec;
  sizeSpec.min = 1;
  sizeSpec.max = size;
  int bytesTransferPerRun = Final_Top_BatchNormalization_Simple_Size(&sizeSpec);

  int transferSize = sizeSpec.value;

  silent_clear_cache();

  while (Address_IsValid(addr)) {
    int c = Address_GetDim(addr, 1);

    int index = Address_GetValue(addr);

    union {
      int i;
      float f;
    } a, b;

    a.f = A[c];
    b.f = B[c];

    for (int i = 0; i < size; i += transferSize) {
      int trueSize = MIN(size - i, transferSize);
      Final_Top_BatchNormalization_Simple(x, o, index + i, trueSize, a.i, b.i);
      StartAccelerator();
    }

    Address_Advance(addr);
  }

  EndAccelerator();

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  MarkPop(outerMark);

  return o;
}\n"""
    )


bathcNormSpec = OnnxOperatorSpec(
    "BatchNormalization",
    9,
    EmitBatchNormalization,
    batchNormalizationStructure,
    batchNormalizationAttributes,
    True,
)
bathcNormSpec.emitFixed = EmitFixedBatchNorm
AddSpec(bathcNormSpec)

#
# DROPOUT
#

dropoutAttributes = {"ratio": MakeAttrFloat(0.5)}

dropoutStructure = [
    ["numberInputDims", "int"],
    ["ratio", "float"],
    ["inputDims", ["int64_t", "numberInputDims"]],
]


def EmitDropout(emitter, op: Operation):
    dims = len(op.inputDimensions[0])

    emitter.I32(dims)
    emitter.F32(0.0)
    emitter.I64Array(op.inputDimensions[0])


def EmitFixedDropout(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"DropoutFunc_{index}"

    f.write(f"void* {funcName}(void* input,void* output)" + "{\n")

    inputA = op.inputDimensions[0]

    f.write(" int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(f" int size = {TensorSize(inputA)};\n")

    # TODO: Dropout is basically just a simple copy from one side to the other
    #       We could remove this operation if we push the info to the memory allocator routine.
    f.write(
        """
  float *asFloatIn = (float *)input;
  float *asFloatOut = (float *)out;

  for (int i = 0; i < size; i++) {
    asFloatOut[i] = asFloatIn[i];
  }

  return input;
}\n"""
    )


dropoutSpec = OnnxOperatorSpec(
    "Dropout", 10, EmitDropout, dropoutStructure, dropoutAttributes, True
)
AddSpec(dropoutSpec)

#
# LRN
#

lrnAttributes = {
    "alpha": MakeAttrFloat(0.0001),
    "beta": MakeAttrFloat(0.75),
    "bias": MakeAttrFloat(1.0),
    "size": MakeAttrInteger(None),
}

lrnStructure = [
    ["numberInputDims", "int"],
    ["alpha", "float"],
    ["beta", "float"],
    ["bias", "float"],
    ["size", "int"],
    ["inputDims", ["int64_t", "numberInputDims"]],
]


def EmitLRN(emitter, op: Operation):
    dims = len(op.inputDimensions[0])
    attr = GetAttributesForOperator(op)

    alpha = attr["alpha"]
    beta = attr["beta"]
    bias = attr["bias"]
    size = attr["size"]

    emitter.I32(dims)
    emitter.F32(alpha)
    emitter.F32(beta)
    emitter.F32(bias)
    emitter.I32(size)

    emitter.I64Array(op.inputDimensions[0])


def EmitFixedLRN(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"LRNFunc_{index}"

    f.write(f"void* {funcName}(void* input,void* out)" + "{\n")

    inputA = op.inputDimensions[0]
    attr = GetAttributesForOperator(op)

    n = attr["size"]
    k = attr["bias"]
    a = attr["alpha"]
    b = attr["beta"]

    f.write(" int64_t inputDims[] = {" + ",".join([str(x) for x in inputA]) + "};\n")
    f.write(f" int numberInputDims = {len(inputA)};\n")
    f.write(f" int n = {n};\n")
    f.write(f" float k = {k};\n")
    f.write(f" float a = {a};\n")
    f.write(f" float b = {b};\n")

    f.write(
        """
  ArenaMark outerMark = MarkArena(arena);

  int N = inputDims[0];
  int C = inputDims[1];
  int H = inputDims[2];
  int W = inputDims[3];

  float aDivSize = a / ((float)n);

  float *in = (float *)input;
  float *output = (float *)out;

  int64_t NHWCDims[] = {inputDims[0], inputDims[2], inputDims[3], inputDims[1]};

  Tensor tempInputTensor = PushTensor(arena, NHWCDims, 4);
  float *tempInput = tempInputTensor.data;

  Tensor tempOutputTensor = PushTensor(arena, NHWCDims, 4);
  float *tempOutput = tempOutputTensor.data;

  // Convert NCHW to NHWC
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      for (int c = 0; c < C; c++) {
        int NCHW_Index = c * (H * W) + y * W + x;
        int NHWC_Index = y * (W * C) + x * C + c;

        tempInput[NHWC_Index] = in[NCHW_Index];
      }
    }
  }

  Final_Top_LRN_LoadMantissa(logMantissaTable, LOG_MANTISSA_TABLE_SIZE);
  Final_Top_LRN_LoadExp(expTable, EXP_TABLE_SIZE);
  Final_Top_LRN_LoadFrac(expMantissaTable, EXP_MANTISSA_TABLE_SIZE);
  Final_Top_LRN_InitConsts(VERSAT_CONVERT(aDivSize, uint32_t),
                           VERSAT_CONVERT(b, uint32_t),
                           VERSAT_CONVERT(k, uint32_t), log2Val);

  int64_t size = CalculateSizeOfDim(inputDims, 4);
  float *buffer = PushArray(arena, size, float);

  AddressGen addrInst = StartAddress(NHWCDims, NHWCDims, numberInputDims);
  AddressGen *addr = &addrInst;
  for (; Address_IsValid(addr); Address_Advance(addr)) {
    int y = Address_GetDim(addr, 1);
    int x = Address_GetDim(addr, 2);
    int c = Address_GetDim(addr, 3);

    int lowerBound = MAX(0, c - n / 2);
    int upperBound = MIN(C - 1, c + n / 2);

    int index = Address_GetValue(addr);

    int yx = y * W * C + x * C;

    Final_Top_LRN_Simple(&tempInput[yx], &buffer[index], lowerBound,
                         upperBound + 1 - lowerBound);
    StartAccelerator();
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  for (int i = 0; i < size; i++) {
    tempOutput[i] = tempInput[i] / buffer[i];
  }

  // Convert NHWC to NCHW
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      for (int c = 0; c < C; c++) {
        int NCHW_Index = c * (H * W) + y * W + x;
        int NHWC_Index = y * (W * C) + x * C + c;

        output[NCHW_Index] = tempOutput[NHWC_Index];
      }
    }
  }

  MarkPop(outerMark);

  return output;
}\n"""
    )


# NOTE: We could improve LRN precision by using more internal memory but we are kinda
#       trying to keep memory usage low (while making sure that everything works fine)
#       and later on we can handle the tradeoff between performance vs memory vs precision.
lrnSpec = OnnxOperatorSpec(
    "LRN",
    11,
    EmitLRN,
    lrnStructure,
    lrnAttributes,
    True,
    BroadcastType.NO_BROADCAST,
    0.1,
)
lrnSpec.emitFixed = EmitFixedLRN
AddSpec(lrnSpec)

#
# GEMM
#

gemmAttributes = {
    "alpha": MakeAttrFloat(1.0),
    "beta": MakeAttrFloat(1.0),
    "transA": MakeAttrInteger(0),
    "transB": MakeAttrInteger(0),
}

gemmStructure = [
    ["numberInputDims", "int"],
    ["alpha", "float"],
    ["beta", "float"],
    ["transA", "int"],
    ["transB", "int"],
    ["aDims", ["int64_t", "numberInputDims"]],
    ["bDims", ["int64_t", "numberInputDims"]],
    ["cDims", ["int64_t", "numberInputDims"]],
]


def EmitGemm(emitter, op: Operation):
    dims = len(op.inputDimensions[0])
    attr = GetAttributesForOperator(op)

    alpha = attr["alpha"]
    beta = attr["beta"]
    transA = attr["transA"]
    transB = attr["transB"]

    emitter.I32(dims)
    emitter.F32(alpha)
    emitter.F32(beta)
    emitter.I32(transA)
    emitter.I32(transB)

    cShape = None
    if len(op.inputDimensions) > 2:
        cShape = op.inputDimensions[2]

    assert cShape  # TODO: Need to handle this being optional
    if len(cShape) == 1:
        cShape = [1, cShape[0]]

    emitter.I64Array(op.inputDimensions[0])
    emitter.I64Array(op.inputDimensions[1])
    emitter.I64Array(cShape)


def EmitFixedGemm(f: typing.TextIO, versat: VersatEnv, index: int, op: Operation):
    funcName = f"GemmFunc_{index}"

    f.write(f"void* {funcName}(void *inA, void *inB, void *inC, void *out)" + "{\n")

    aDims = op.inputDimensions[0]
    bDims = op.inputDimensions[1]
    attr = GetAttributesForOperator(op)

    alpha = attr["alpha"]
    beta = attr["beta"]
    transA = attr["transA"]
    transB = attr["transB"]

    cShape = None
    if len(op.inputDimensions) > 2:
        cShape = op.inputDimensions[2]

    assert cShape  # TODO: Need to handle this being optional
    if len(cShape) == 1:
        cShape = [1, cShape[0]]

    f.write(" int64_t aDims[] = {" + ",".join([str(x) for x in aDims]) + "};\n")
    f.write(" int64_t bDims[] = {" + ",".join([str(x) for x in bDims]) + "};\n")
    f.write(" int64_t cDims[] = {" + ",".join([str(x) for x in cShape]) + "};\n")

    f.write(f" int alpha = {alpha};\n")
    f.write(f" int beta = {beta};\n")
    f.write(f" float transA = {transA};\n")
    f.write(f" float transB = {transB};\n")

    f.write(
        """
  ArenaMark outerMark = MarkArena(arena);

  float *viewA = (float *)inA;
  float *viewB = (float *)inB;
  float *viewC = (float *)inC;
  float *viewOut = (float *)out;

  int AH = aDims[0]; // 1
  int AW = aDims[1]; // 4

  int BH = bDims[0];
  int BW = bDims[1];

  int CH = cDims[0];
  int CW = cDims[1];

  int trueAW = AW;
  int trueAH = AH;
  if (transA) {
    trueAW = AH;
    trueAH = AW;
  }

  // Since we only allocate one line no point in trying to simplify the
  // allocation
  float *tempA = PushArray(arena, AH, float);

  int trueBW = BW;
  int trueBH = BH;
  if (transB) {
    trueBW = BH;
    trueBH = BW;
  }

  int OH = trueAH;
  int OW = trueBW;

  int broadCastH = (OH == CH && OH != 1) ? 1 : 0;
  int broadCastW = (OW == CW && OW != 1) ? 1 : 0;

  int64_t dimsOut[2] = {OH, OW};

  int valA = 0;
  int valB = 0;
  int valO = 0;

  // By default we transpose B in order to implement the multiplication phase
  // directly. Which means that we do the opposite when we want to "transpose"
  // B.

  float *properBInput = viewB;
  if (!transB) {
    int totalBSize = BH * BW;
    float *tempB = PushArray(arena, totalBSize, float);

    for (int y = 0; y < BH; y++) {
      for (int x = 0; x < BW; x++) {
        // Transposing B
        tempB[x * BH + y] = viewB[y * BW + x + valB];
      }
    }

    properBInput = tempB;
  }

  Final_Top_Gemm_Alpha(NoConvert(alpha));

  for (int y = 0; y < OH; y++) {
    float *properAInput = &viewA[y * AW];
    if (transA) {
      for (int x = 0; x < AH; x++) {
        // Transposing A
        tempA[x] = viewA[x * AW + y];
      }
      properAInput = tempA;
    }

    silent_clear_cache();

    for (int x = 0; x < OW; x++) {
      float *lineAStart = properAInput;
      float *lineBStart = &properBInput[x * trueAW];

      float *out = &viewOut[y * OW + x + valO];

      int cIndex = y * (broadCastH ? CW : 0) + x * (broadCastW ? 1 : 0);

      float cVal = viewC[cIndex];

      Final_Top_Gemm_CValue(NoConvert(cVal * beta));

      Final_Top_Gemm_Simple(lineAStart, lineBStart, trueAW);
      Final_Top_Gemm_Output(out, 1, trueAW);
      Final_Top_Gemm_Stride(trueAW);

      // config->myAccum.strideMinusOne = trueAW - 1;

      StartAccelerator();

      silent_clear_cache();
    }
  }

  VERSAT_DisableReadsAndWrites();
  RunAccelerator(2);

  MarkPop(outerMark);

  return viewOut;
}\n"""
    )


gemmSpec = OnnxOperatorSpec("Gemm", 12, EmitGemm, gemmStructure, gemmAttributes, True)
gemmSpec.emitFixed = EmitFixedGemm
AddSpec(gemmSpec)

#
# PAD
#

padAttributes = {
    "mode": MakeAttrBoundedString(["constant", "reflect", "edge"], "constant"),
    "pads": MakeAttrAxisPairList(0),
    "value": MakeAttrFloat(0.0),
}

padStructure = [
    ["dims", "int"],
    ["mode", "int"],
    ["constant", "float"],
    ["inputDims", ["int64_t", "dims"]],
    ["outputDims", ["int64_t", "dims"]],
    ["pad", ["int64_t", "dims * 2"]],
]


def EmitPad(emitter, op: Operation):
    dims = len(op.inputDimensions[0])
    attr = GetAttributesForOperator(op)

    emitter.I32(dims)

    if attr["mode"] == "constant":
        emitter.I32(0)
    if attr["mode"] == "reflect":
        emitter.I32(1)
    if attr["mode"] == "edge":
        emitter.I32(2)

    emitter.F32(attr["value"])

    emitter.I64Array(op.inputDimensions[0])
    emitter.I64Array(op.outputDimensions[0])
    emitter.I64Array(attr["pads"])


padSpec = OnnxOperatorSpec("Pad", 13, EmitPad, padStructure, padAttributes, False)
AddSpec(padSpec)

#
# FIXPAD
#

fixPadAttributes = {
    "pads": MakeAttrAxisPairList(0),
    "value": MakeAttrFloat(0.0),
}

fixPadStructure = [
    ["dims", "int"],
    ["constant", "float"],
    ["outputDims", ["int64_t", "dims"]],
    ["pad", ["int64_t", "dims * 2"]],
]


def EmitFixPad(emitter, op: Operation):
    dims = len(op.outputDimensions[0])
    attr = GetAttributesForOperator(op)

    emitter.I32(dims)
    emitter.F32(attr["value"])

    emitter.I64Array(op.outputDimensions[0])
    emitter.I64Array(attr["pads"])


fixpadSpec = OnnxOperatorSpec(
    "FixPad", 254, EmitFixPad, fixPadStructure, fixPadAttributes, False
)
AddSpec(fixpadSpec)

#
# NIL
#

nilSpec = OnnxOperatorSpec("NIL", 255, lambda *args: None, [], {}, False)
AddSpec(nilSpec)
