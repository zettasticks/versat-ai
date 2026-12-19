import struct
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

# from versai.model.definitions import *

"""

byte        PackArrayNoHeader(array, endianess: Endianess = Endianess.NATIVE)
PackedArray PackMultipleArrays(arrayList, endianess: Endianess = Endianess.NATIVE)


"""


class Endianess(Enum):
    NATIVE = auto()  # NATIVE
    LITTLE_ENDIAN = auto()
    BIG_ENDIAN = auto()


def NormalizeArray(arr, elementToRepeat, minElementCount=None):
    if minElementCount == None:
        minElementCount = len(arr)

    if len(arr) < minElementCount:
        arr += [elementToRepeat] * (minElementCount - len(arr))

    return arr


class BinaryPacker:
    __slots__ = [
        "content",
        "u32Packer",
        "u64Packer",
        "i32Packer",
        "i64Packer",
        "f32Packer",
    ]

    def __init__(self, endianess: Endianess = Endianess.NATIVE):
        endianArg = ""
        if endianess == Endianess.NATIVE:
            endianArg = "@"
        elif endianess == Endianess.LITTLE_ENDIAN:
            endianArg = "<"
        elif endianess == Endianess.BIG_ENDIAN:
            endianArg = ">"
        else:
            assert False

        self.content = bytearray()
        self.i32Packer = struct.Struct(f"{endianArg}i")
        self.u32Packer = struct.Struct(f"{endianArg}I")
        self.i64Packer = struct.Struct(f"{endianArg}q")
        self.u64Packer = struct.Struct(f"{endianArg}Q")
        self.f32Packer = struct.Struct(f"{endianArg}f")

    def U32(self, val):
        self.content += self.u32Packer.pack(val)

    def I32(self, val):
        self.content += self.i32Packer.pack(val)

    def U64(self, val):
        self.content += self.u64Packer.pack(val)

    def I64(self, val):
        self.content += self.i64Packer.pack(val)

    def F32(self, val):
        self.content += self.f32Packer.pack(val)

    def PrependU32(self, val):
        self.content = self.u32Packer.pack(val) + self.content

    def I32Array(self, arr, minElementCount=None):
        arr = NormalizeArray(arr, 0, minElementCount)
        for x in arr:
            self.I32(x)

    def I64Array(self, arr, minElementCount=None):
        arr = NormalizeArray(arr, 0, minElementCount)
        for x in arr:
            self.I64(x)

    def DataSource(self, sourceType, val, totalSize):
        self.U32(sourceType)
        self.U32(val)
        self.U32(totalSize)

    def Append(self, val):
        self.content += val

    def GetSize(self):
        return len(self.content)

    def GetContent(self):
        return bytearray(self.content)


#
# Packed arrays
#


@dataclass
class PackedArrays:
    data: bytes
    offsets: list[int]


def PackArrayNoHeader(array, endianess: Endianess = Endianess.NATIVE):
    dtype = array.dtype
    data = BinaryPacker(endianess)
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
