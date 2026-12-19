import sys

from skl2onnx.helpers.onnx_helper import select_model_inputs_outputs
from skl2onnx.helpers.onnx_helper import save_onnx_model

import onnx
import onnxruntime as ort

"""

# ONNX graph functions

bool  ONNX_CheckIfOutputExists(model, name)
model ONNX_RenameNode(model, originalName, newName)
model ONNX_AddOutputsToEachNode(model, prefixIn="INTERMEDIATE")

# 

"""


def ONNX_CheckIfOutputExists(model, name):
    for i in range(len(model.graph.node)):
        for j in range(len(model.graph.node[i].input)):
            if model.graph.node[i].input[j] == name:
                return True

        for j in range(len(model.graph.node[i].output)):
            if model.graph.node[i].output[j] == name:
                return True

    for i in range(len(model.graph.input)):
        if model.graph.input[i].name == name:
            return True

    for i in range(len(model.graph.output)):
        if model.graph.output[i].name == name:
            return True

    return False


def ONNX_RenameNode(model, originalName, newName):
    for i in range(len(model.graph.node)):
        for j in range(len(model.graph.node[i].input)):
            if model.graph.node[i].input[j] == originalName:
                model.graph.node[i].input[j] = newName

        for j in range(len(model.graph.node[i].output)):
            if model.graph.node[i].output[j] == originalName:
                model.graph.node[i].output[j] = newName

    for i in range(len(model.graph.input)):
        if model.graph.input[i].name == originalName:
            model.graph.input[i].name = newName

    for i in range(len(model.graph.output)):
        if model.graph.output[i].name == originalName:
            model.graph.output[i].name = newName

    return model


def ONNX_AddOutputsToEachNode(model, prefixIn="INTERMEDIATE"):
    onnx.checker.check_model(model)

    shape = onnx.shape_inference.infer_shapes(model)
    nodeNameToOutputTensor = {}
    for index, node in enumerate(shape.graph.value_info):
        nodeNameToOutputTensor[node.name] = node.type.tensor_type

    sess = ort.InferenceSession(shape.SerializeToString())
    modelProperOutputs = [x.name for x in sess.get_outputs()]

    for output in modelProperOutputs:
        if output in nodeNameToOutputTensor:
            del nodeNameToOutputTensor[output]

    nodesToAdd = []
    for index, node in enumerate(model.graph.node):
        if node.output[0] in nodeNameToOutputTensor:
            nodesToAdd.append(node.output[0])

    for name in modelProperOutputs:
        nodesToAdd.append(name)

    newModel = select_model_inputs_outputs(model, outputs=nodesToAdd)

    for index, name in enumerate(nodesToAdd):
        # We do not want to rename the actual outputs, we still want to be able to test this model exactly as it started
        if name in modelProperOutputs:
            continue

        newName = f"{prefix}_{index}"
        if ONNX_CheckIfOutputExists(newModel, name):
            # TODO: We need to change this
            print("Output already exists, select a new prefix and try again")
            sys.exit(-1)

        newModel = ONNX_RenameNode(newModel, name, newName)

    shaped = onnx.shape_inference.infer_shapes(newModel)
    return shaped
