import sys
import pickle
import numpy as np
import io
import os

from versai.model.definitions import *
from versai.model.utils import *
from versai.model.memoryAllocator import *
from versai.onnx.utils import ONNX_AddOutputsToEachNode
from versai.onnx.operators import *
from versai.codegen.structBuilder import StructBuilder

from versai.model.utils import CM_UnserializeFromFile


def CalculateOffsetFromSize(sizes: list[int]):
    offset = 0
    result = [offset]
    for size in sizes[:-1]:
        offset += size
        result.append(offset)

    totalSize = offset + sizes[-1]
    return result, totalSize


def PackArrayNoHeader(array, endianess: Endianess = Endianess.NATIVE):
    dtype = array.dtype
    data = StructBuilder(endianess)
    for index in np.ndindex(array.shape):
        x = array[index]
        if dtype == np.int64:
            data.I64(x)
        else:
            data.F32(x)

    return data.GetContent()


def PackMultipleArrays(arrayList, endianess: Endianess = Endianess.NATIVE):
    data = bytearray()
    offsets = []
    for array in arrayList:
        offsets.append(len(data))
        data += PackArrayNoHeader(array)

    return PackedArrays(data, offsets)


def RemoveContentExcept(packed: PackedArrays, indexesToPreserveInOrder: list[int]):
    content = bytearray()

    newOffsets = []
    for index in indexesToPreserveInOrder:
        offset = packed.offsets[index]

        nextOffset = 0
        if index + 1 < len(packed.offsets):
            nextOffset = packed.offsets[index + 1]
        else:
            nextOffset = len(packed.data)

        newOff = len(content)
        content = content + packed.data[offset:nextOffset]
        newOffsets.append(newOff)

    if len(newOffsets):
        return PackedArrays(content, newOffsets)
    else:
        return PackedArrays(bytearray(), [])


def RemoveContent(packed: PackedArrays, indexMap: dict[int, int]):
    content = bytearray()

    newOffsets = [0]
    finalIndexToPackIndex = {}

    for packIndex, finalIndex in indexMap:
        finalIndexToPackIndex[finalIndex] = packIndex


def CM_GenerateDebugInference(
    cModelFilePath: str,
    binOutputLocation: str,
    sourceOutputLocation: str,
    namespace: str,
    generateFixedSoft: bool = False,
):

    # focusLayerRange: [int, int] = None,
    # debugSoftware: bool = False, #
    debugSoftware = False

    # TODO: It would be better if we could check all the inputs for correctness.
    if not isinstance(namespace, str) or not namespace.isidentifier():
        print("Need a valid namespace name. Needs to follow identifier rules")
        sys.exit(0)
    if len(namespace) > 32:
        print(
            "Error, namespace cannot be larger than 32 bytes. Choose a more reasonable namespace name"
        )
        sys.exit(0)

    with open(cModelFilePath, "rb") as f:
        cModel = CM_UnserializeFromFile(f)

    # At this point graph is compressed. Node indexes match array
    # index and any superfluous data has been removed
    CalculateMemoryAllocations(cModel)

    # Pack inputs
    allInputData = []
    for op in cModel.operations:
        for i, inp in enumerate(op.inputs):
            if inp.sourceType == DataSourceType.MODEL_INPUT:
                index = len(allInputData)
                allInputData.append(inp.data)
                op.inputs[i].index = index

    packedInputs = PackMultipleArrays(allInputData)

    # Pack initializers
    allInitializers = []
    for op in cModel.operations:
        for inp in op.inputs:
            if inp.sourceType == DataSourceType.INITIALIZER:
                assert inp.index == len(allInitializers)
                allInitializers.append(inp.data)

    packedInitializers = PackMultipleArrays(allInitializers)

    # Pack correct outputs
    # Since we need all the outputs to verify correctness, might as well pack everything. In a proper impl we would go through the graph and count the amount of proper outputs instead.
    amountOfOutputs = len(cModel.operations)
    allOutputData = [None] * amountOfOutputs
    compactCorrectData = []
    for op in cModel.operations:
        if op.correctOutputData is not None:
            compactCorrectData.append(op.correctOutputData)
        else:
            # We store a single zero since its easier than an empty value
            # At the emitter stage we also set a flag to avoid checking meaning that we
            # could store whatever we wanted in here. Sending one value is just easier
            compactCorrectData.append(np.zeros(1, dtype=np.float32))

    packedCorrectData = PackMultipleArrays(compactCorrectData)

    # All nodes get their data from the valid data array
    # Basically any error in any node does not propagate to other nodes (only for validation purposes)
    useValidDataAsInput = True
    debugging = True
    if not debugging:
        useValidDataAsInput = False

    correctDataSize = len(packedCorrectData.data)
    inputSize = len(cModel.modelInputs)

    totalInputSize = 0
    inputOffsets = [0]
    inputSizes = [0]

    if len(allInputData) > 0:
        inputSizes = [TensorByteSize(x.shape) for x in allInputData]
        inputOffsets, totalInputSize = CalculateOffsetFromSize(inputSizes)

    print(inputOffsets, totalInputSize)

    #
    # Testing versat repl mechanisms
    #
    # If we want to run onnx and versat at the same time then
    # we need to handle the package problem.
    versatExeName = os.path.join(os.path.expandvars("$VERSAT_DEV_PATH"), "versat")
    # versatExeName = "versat"
    args = [
        versatExeName,
        "/home/z/AA/AI/versat_ai/versatSpec.txt",
        "-b32",
        "--profile",
        "--debug",
        "-p",
        "csrs_",
        "-t",
        "Final",
        "-u",
        "/home/z/AA/AI/versat_ai/hardware/units",
        "-o",
        "/home/z/AA/AI/versat_ai/submodules/iob_versat/hardware/src",
        "-O",
        "/home/z/AA/AI/versat_ai/submodules/iob_versat/software",
        "-g",
        "/home/z/AA/AI/debug",
        "-AAddCount=1",
        "-AConvGridX=1",
        "-AConvGridY=1",
        "--repl",
    ]

    print("Gonna start versat\n")
    process = sp.Popen(
        args,
        bufsize=1,
        universal_newlines=True,
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        stderr=sp.PIPE,
    )

    versatDone = False
    try:
        print("Gonna block on readline")
        while 1:
            line = process.stdout.readline()
            if not line:
                break
            if "[DONE]" in line:
                break

        print("Ready to accept commands")
    except sp.TimeoutExpired as e:
        print("Timeout")
    except os.OSError as e:
        print("OSError")
    except io.BlockingIOError as e:
        print("BlockingError")
    except:
        print("Undefined exception")

    versat = VersatEnv(process)

    # sys.exit(-1)

    #
    # Generate fixed accel code
    #
    with open("software/src/fixed_accel.c", "w") as f:
        #
        # Fixed functions
        #
        if not generateFixedSoft:
            f.write("// Fixed soft was disabled")

        if generateFixedSoft:
            f.write('#include "versat_private.h"\n')
            f.write('#include "versat_accel.h"\n\n')
            for index, op in enumerate(cModel.operations):
                spec = operatorNameToSpec[op.opName]
                if not spec.emitFixed:
                    print(f"Currently fixed is not implemented for: {spec.name}")
                    continue

                print(op.opName, spec)
                spec.emitFixed(f, versat, index, op)

            def OutputInferenceFunction(debugging, fuctionName, useVersat, measureTime):
                if debugging:
                    f.write(
                        f"\nInferenceOutput {fuctionName}(void* outputMemory,void* temporaryMemory,void** inputs,void* modelMemory,void* correctInput)"
                        + "{\n"
                    )
                else:
                    f.write(
                        f"\nInferenceOutput {fuctionName}(void* outputMemory,void* temporaryMemory,void** inputs,void* modelMemory)"
                        + "{\n"
                    )

                opSeen = {}
                for index, c in enumerate(cModel.operations):
                    content = []
                    for inp in c.inputs:
                        if inp.sourceType == DataSourceType.INITIALIZER:
                            content.append(
                                f"VERSAT_OFFSET_PTR(modelMemory,{packedInitializers.offsets[inp.index]})"
                            )
                        elif inp.sourceType == DataSourceType.MODEL_INPUT:
                            content.append(f"inputs[{inp.index}]")
                        else:
                            if debugging:
                                content.append(
                                    f"VERSAT_OFFSET_PTR(correctInput,{packedCorrectData.offsets[inp.index]})"
                                )
                            else:
                                content.append(f"res_{inp.index}")

                    outputStr = ""
                    if c.outputMemoryAddress.memType == MemoryType.TEMP:
                        outputStr = f"VERSAT_OFFSET_PTR(temporaryMemory,{c.outputMemoryAddress.offset})"
                    else:
                        outputStr = f"VERSAT_OFFSET_PTR(outputMemory,{c.outputMemoryAddress.offset})"

                    funcName = f"{c.opName}Func_{index}"

                    # functionName = OperationToFunctionName(c, useVersat)

                    opIndex = opSeen.get(c.opName, -1) + 1
                    opSeen[c.opName] = opIndex
                    # if debugging:
                    #    f.write(f'  versat_printf("Gonna run layer {index}\\n");\n')

                    if measureTime:
                        f.write(f"  {namespace}_time[{index}] = versat_time();\n")

                    f.write(
                        f"  void* res_{index} = "
                        + funcName
                        + "("
                        + ",".join(content)
                        + f",{outputStr});\n"
                    )
                    if debugging and (IsOperatorRegistered(c.opName)):
                        f.write("  {\n")
                        f.write("  LayerInfo layer = {};\n")
                        f.write(
                            f"  layer.outputSize = {TensorByteSize(c.outputDimensions[0])};\n"
                        )
                        f.write(f'  layer.typeName = "{c.opName}";\n')

                        f.write(
                            f"  AssertAlmostEqual(res_{index},VERSAT_OFFSET_PTR(correctInput,{packedCorrectData.offsets[c.nodeIndex]}),{index},0.001f,&layer);\n"
                        )
                        f.write("  }\n")

                if measureTime:
                    f.write(
                        f"  {namespace}_time[{len(cModel.operations)}] = versat_time();\n"
                    )

                f.write("  return (InferenceOutput){};\n")
                f.write("}\n")

            OutputInferenceFunction(
                True, f"{namespace}_SoftwareRunInference", False, False
            )

    # Generate the structures of the operators.
    # Easier to do this automatically in order to ensure that data matches
    # NOTE: This generates the same code regardless of the test model. We could extract this part into a different flow
    #       but it kinda does not matter since as long as we can guarantee that this gets generated before the test gets compiled
    #       it makes no difference
    with open(
        os.path.join(sourceOutputLocation, f"versat_ai_operators_meta.h"), "w"
    ) as f:
        allOperatorSpecsDict = GetAllOperatorSpecs()

        def OperatorIndex(opName):
            spec = allOperatorSpecsDict[opName]
            return spec.index

        f.write("// File generated by onnxMain.py.\n// Do not modify\n")
        f.write("#ifndef VERSAT_AI_OPERATORS_META\n")
        f.write("#define VERSAT_AI_OPERATORS_META\n\n")

        f.write("typedef enum {\n")
        f.write(
            ",\n".join(
                f"  OperatorType_{opName} = {OperatorIndex(opName)}"
                for opName in allOperatorSpecsDict
            )
        )
        f.write("\n} OperatorType;\n\n")

        f.write(
            "static inline char* VERSAT_OperatorName(int opType,int useSoftware){\n"
        )
        f.write("  switch(opType){\n")
        for opName in allOperatorSpecsDict:
            spec = allOperatorSpecsDict[opName]
            f.write(f"    case {spec.index}: " + "{\n")
            f.write("      if(useSoftware){\n")
            f.write(f'        return "Soft_{opName}";\n')
            f.write("      } else {\n")
            f.write(f'        return "Versat_{opName}";\n')
            f.write("      }\n")
            f.write("    } break;\n")
        f.write('  return "";\n')
        f.write("  }\n")
        f.write("}\n\n")

        # Common enums
        f.write("typedef enum {\n")
        f.write(
            ",\n".join(
                f"  PaddingType_{member.name} = {member.value}"
                for member in PaddingType
            )
        )
        f.write("\n} PaddingType;\n\n")

        for opName in allOperatorSpecsDict:
            spec = allOperatorSpecsDict[opName]
            if not len(spec.emitStructure):
                continue

            structure = spec.emitStructure

            # Separate data into static and variable
            # All static data must come before all variable data
            # We have an assert for this and if it triggers is because programmer
            # provided the data in the wrong format.
            # Data must also align with the output of the emitter function
            # TODO: We might automatize this part better in the future but for now it suffices
            isVariable = False
            staticData = []
            variableData = []
            for name, typeInfo in structure:
                typeName = typeInfo
                if isinstance(typeInfo, list) or isinstance(typeInfo, tuple):
                    isVariable = True
                    variableData.append((name, typeInfo[0], typeInfo[1]))
                    assert isVariable
                else:
                    staticData.append((name, typeName))
                    assert not isVariable

            f.write("typedef struct {\n")
            for name, typeName in staticData:
                f.write(f"  {typeName} {name};\n")

            f.write("  // Followed by\n")
            for name, typeName, size in variableData:
                f.write(f"  // {typeName} {name}[{size}];\n")

            f.write("} " + f"{opName}Info;\n\n")

            name, typeName, size = variableData[0]
            defineName = f"VERSAT_{opName}Info_{name}"
            f.write(
                f"#define {defineName}(INFO) (({typeName} *) VERSAT_OFFSET_PTR(INFO,sizeof({opName}Info)))\n"
            )

            lastDefineName = defineName
            lastSize = size
            lastTypeName = typeName
            for name, typeName, size in variableData[1:]:
                defineName = f"VERSAT_{opName}Info_{name}"

                f.write(
                    f"#define {defineName}(INFO) (({typeName} *) VERSAT_OFFSET_PTR({lastDefineName}(INFO),INFO->{lastSize} * sizeof({lastTypeName})))\n"
                )

                lastDefineName = defineName
                lastSize = size
                lastTypeName = typeName
            f.write("\n")

        f.write("#endif // VERSAT_AI_OPERATORS_META")

    # Output generic version
    # NOTE: Care when making changes, data needs to line up with CompiledModel structure
    # TODO: A better way would be to have this also generate the struct and the code
    #       to iterate the data, therefore guaranteeing that stuff lines up correctly.
    #       This is good enough for now and it would only be worth it if we end up changing
    #       this stuff a lot more and I currently doubt that we will.
    packer = StructBuilder()
    packer.U32(cModel.outputMemoryNeeded)
    packer.U32(cModel.tempMemoryNeeded)
    packer.U32(len(packedInitializers.data))
    packer.U32(correctDataSize)
    packer.U32(totalInputSize)

    # TODO: We use allInputData since the cModel.modelInputs is not correctly sync with the rest of the changes.
    packer.U32(len(allInputData))
    packer.U32(len(cModel.operations))

    if len(allInputData) > 0:
        # NOTE: We are not using input sizes so I think we might just skip this
        #       Only input offsets are actually needed.
        # for size in inputSizes:
        #    packer.U32(size)
        for offsets in inputOffsets:
            packer.U32(offsets)

    # Emit operators itself
    for op in cModel.operations:
        spec = operatorNameToSpec[op.opName]

        opInfo = StructBuilder()

        # Operator size gets prepended at the end.

        opInfo.U32(spec.index)
        opInfo.U32(debugSoftware)
        opInfo.F32(spec.floatPrecision)

        if op.outputMemoryAddress.memType == MemoryType.TEMP:
            opInfo.DataSource(1, op.outputMemoryAddress.offset, 0)
        else:
            opInfo.DataSource(0, op.outputMemoryAddress.offset, 0)

        outputSize = 0
        for x in op.outputDimensions:
            outputSize += TensorByteSize(x)

        if op.correctOutputData is not None:
            opInfo.U32(outputSize)
            opInfo.DataSource(
                4, packedCorrectData.offsets[op.nodeIndex], outputSize
            )  # Size of float
        else:
            opInfo.U32(0)
            opInfo.U32(0)
            opInfo.U32(0)

        opInfo.U32(len(op.inputs))

        for inp in op.inputs:
            found = False

            inpByteSize = 0
            if inp.tensorDims:
                inpByteSize += TensorByteSize(inp.tensorDims)

            if not found and inp.sourceType == DataSourceType.INITIALIZER:
                found = True
                opInfo.DataSource(3, packedInitializers.offsets[inp.index], inpByteSize)
            if not found and inp.sourceType == DataSourceType.MODEL_INPUT:
                found = True
                opInfo.DataSource(2, inp.index, inpByteSize)

            outputOp = None
            if not found:
                outputNodeIndex = inp.index

                # Need to get the position of the output from a previous node.
                outputOp = cModel.operations[outputNodeIndex]

            if not found and useValidDataAsInput:
                if outputOp.correctOutputData is not None:
                    found = True
                    opInfo.DataSource(
                        4, packedCorrectData.offsets[inp.index], inpByteSize
                    )
            if not found:
                found = True
                if outputOp.outputMemoryAddress.memType == MemoryType.TEMP:
                    opInfo.DataSource(
                        1, outputOp.outputMemoryAddress.offset, inpByteSize
                    )
                else:
                    opInfo.DataSource(
                        0, outputOp.outputMemoryAddress.offset, inpByteSize
                    )

        # Emit operation info
        EmitParameterList(opInfo, op)

        size = opInfo.GetSize()
        opInfo.PrependU32(size + 4)

        packer.Append(opInfo.GetContent())

    dataContent = packer.GetContent()

    try:
        os.makedirs(binOutputLocation, exist_ok=True)
    except:
        return

    if debugging:
        with open(
            os.path.join(binOutputLocation, f"{namespace}_inputs.bin"), "wb"
        ) as f:
            f.write(packedInputs.data)
            if len(packedInputs.data) == 0:
                f.write(b"0000")

        with open(
            os.path.join(binOutputLocation, f"{namespace}_correctOutputs.bin"), "wb"
        ) as f:
            f.write(packedCorrectData.data)

    with open(os.path.join(binOutputLocation, f"{namespace}_model.bin"), "wb") as f:
        f.write(packedInitializers.data)

    with open(os.path.join(binOutputLocation, f"{namespace}_metamodel.bin"), "wb") as f:
        f.write(dataContent)
