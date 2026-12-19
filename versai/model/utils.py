import pickle
import io
import numpy as np

from versai.model.definitions import *
from functools import reduce


# TODO: Need to properly handle different types and stuff like that.
def TensorByteSize(tensor: list[int]):
    return reduce(lambda x, y: x * y, tensor) * 4  # 4 because size of float


def TensorSize(tensor: list[int]):
    return reduce(lambda x, y: x * y, tensor)


def M_SerializeNPArray(npArray):
    if npArray is None:
        return None

    fakeFile = io.BytesIO()
    np.save(fakeFile, npArray, False)
    return fakeFile.getvalue()


def M_UnserializeNPArray(serialized):
    fakeFile = io.BytesIO(serialized)
    array = np.load(fakeFile)
    return array


# File opened in 'wb' mode
def M_SerializeToFile(cModel, file):
    # NOTE: We need to do this otherwise different numpy versions
    #       We silenty replace the data with numpy save and load serialized byte values
    for op in cModel.operations:
        for inp in op.inputs:
            inp.data = M_SerializeNPArray(inp.data)

        op.correctOutputData = M_SerializeNPArray(op.correctOutputData)

    pickle.dump(cModel, file, protocol=5)


def M_UnserializeFromFile(file):
    try:
        cModel = pickle.load(file)
    except Exception as e:
        print(e)
        print("Error unserializing cModel")

    if not cModel:
        return None

    for op in cModel.operations:
        for inp in op.inputs:
            inp.data = M_UnserializeNPArray(inp.data)

        op.correctOutputData = M_UnserializeNPArray(op.correctOutputData)

    return cModel
