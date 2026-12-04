#!/usr/bin/python3

import sys
import os
import glob
import codecs
import argparse
import subprocess as sp
import hashlib
import json
from enum import Enum, auto

# Constants
FOLDER_NAME = "../versat_ai_V0.8.0"
SPEC_NAME = "versatSpec.txt"


# Enums
class TestType(Enum):
    PC_EMUL = auto()
    SIM_RUN = auto()
    FPGA_RUN = auto()


class TestTransferMethod(Enum):
    TRANSFER = auto()
    EMBED_SOURCE_FILE = auto()


# Types

"""
RunInfo is a dict since easier to serialize/deserialize

RunInfo {
    type: str
    specHash: str
}

"""

#
# File checking
#


def GetHash(path):
    hasher = hashlib.md5()
    try:
        with open(path, "rb") as f:
            while True:
                data = f.read(1024 * 64)
                if not data:
                    break
                md5.update(data)
        res = hasher.hexdigest()
    except:
        res = None

    return res


#
# Command running
#


def RunCommand(command):

    print(command)

    try:
        result = sp.run(
            command, capture_output=False, shell=True
        )  # Maybe a bit low for merge based tests, eventually add timeout 'option' to the test itself
    except Exception as e:
        print(f"Except when running command:\n")
        print(command)
        print(f"\nException content: {e}\n\n")
        sys.exit(-1)

    returnCode = result.returncode
    return returnCode


#
# Run Info serialize/deserialize
#


def StoreRunInfo(info):
    try:
        with open(os.path.join(FOLDER_NAME, "runnerInfo.json"), "w") as f:
            json.dump(info, f, indent=2)
    except:
        pass
    return


def GetExistingRunInfo():
    res = None
    try:
        with open(os.path.join(FOLDER_NAME, "runnerInfo.json"), "r") as f:
            res = json.load(f)
    except:
        pass
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Runner",
        description="Runs the entire flow. Select from the list of commands",
    )
    allCommands = ["test", "pc-emul", "sim-run"]
    parser.add_argument("command", choices=allCommands)
    parser.add_argument("--VCD", nargs="?", const="1")
    parser.add_argument("--VCD", nargs="?", const="1")
    parser.add_argument(
        "--TestSource", choices=["TRANSFER", "EMBED"], nargs="?", const="TRANSFER"
    )
    parser.add_argument("testName")
    arguments = parser.parse_args()

    print(arguments)

    previousRun = GetExistingRunInfo()
    specHash = GetHash(SPEC_NAME)

    # Unpack test properties
    vcd = arguments.VCD == "1"

    testType = None
    if arguments.command == "pc-emul":
        testType = TestType.PC_EMUL
    if arguments.command == "sim-run":
        testType = TestType.SIM_RUN

    testSource = None
    if arguments.TestSource == "TRANSFER":
        testSource = TestTransferMethod.TRANSFER
    if arguments.TestSource == "EMBED":
        testSource = TestTransferMethod.EMBED_SOURCE_FILE

    

    if not testType:
        print("Error, no test type defined")

    testName = "Generated"
    # Generate the embedded resource files
    nameIsValid = [False] * 4
    validPaths = []
    if testSource == TestTransferMethod.EMBED_SOURCE_FILE:
        names = ["correctOutputs", "inputs", "metamodel", "model"]
        paths = [os.path.join("resources", f"embed_{name}.o") for name in names]

        for i in range(0, len(names)):
            name = names[i]
            path = paths[i]

            result = -1
            if testType == TestType.PC_EMUL:
                result = RunCommand(
                    f"objcopy --input binary --output elf64-x86-64 --binary-architecture i386:x86-64 resources/{testName}_{name}.bin {path}"
                )

            if testType == TestType.SIM_RUN:
                result = RunCommand(
                    f"riscv64-unknown-elf-objcopy -I binary -O elf32-littleriscv -B riscv resources/{testName}_{name}.bin {path}"
                )

            if result == 0:
                nameIsValid[i] = True
                validPaths.append(path)

        allObjects = " ".join(validPaths)
        RunCommand(f"ar rs resources/embed.a {allObjects}")
    else:
        RunCommand(f"ar rs resources/embed.a")
    RunCommand("cp resources/embed.a software/src")

    # Always generate header file
    with open("software/src/versat_conf.h", "w") as f:
        f.write(
            f"#define TEST_SOURCE_TRANSFER {1 if testSource == TestTransferMethod.TRANSFER else 0}\n"
        )
        f.write(
            f"#define TEST_SOURCE_EMBEDDED {1 if testSource == TestTransferMethod.EMBED_SOURCE_FILE else 0}\n"
        )

        f.write(f"#if TEST_SOURCE_EMBEDDED\n")

        for i, name in enumerate(names):
            f.write(
                f"#define _binary_{name}_bin_start _binary_resources_{testName}_{name}_bin_start\n"
            )
            f.write(
                f"#define _binary_{name}_bin_size _binary_resources_{testName}_{name}_bin_size\n"
            )

            if nameIsValid[i]:
                f.write(
                    f"extern const char _binary_resources_{testName}_{name}_bin_start[];\n"
                )
                f.write(
                    f"extern const char _binary_resources_{testName}_{name}_bin_size[];\n"
                )
            else:
                f.write(
                    f"const char _binary_resources_{testName}_{name}_bin_start[] = "
                    + "{0,0,0,0}"
                    + ";\n"
                )
                f.write(
                    f"const char _binary_resources_{testName}_{name}_bin_size[] = "
                    + "{0,0,0,0}"
                    + ";\n"
                )

        f.write(f"#endif //TEST_SOURCE_EMBEDDED\n")

    # Check fast rules
    needToRecompileVersat = True
    canUseFastRule = True

    """
    if not previousRun:
        canUseFastRule = False

    if previousRun:
        if previousRun["type"] != testType:
            canUseFastRule = False

        if(specHash == previousRun["specHash"]):
            needToRecompileVersat = False

    if(needToRecompileVersat):
        canUseFastRule = False
    """

    error = 0

    print(testType)
    if testType == TestType.PC_EMUL:
        error = error or RunCommand("make clean pc-emul-run")

    if testType == TestType.SIM_RUN:
        if arguments.VCD:
            error = error or RunCommand("make clean sim-run INIT_MEM=1 VCD=1")
        else:
            error = error or RunCommand("make clean sim-run INIT_MEM=1")

    StoreRunInfo({})

    if error:
        print("Error somewhere")
