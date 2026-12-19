#!/usr/bin/python3

#
#   Do not run this script inside the nix-shell or the python environment.
#
#   Some commands:
#
#   ./runner.py --VCD=0 --CheckResult=1 --Profile=0 --FixedSoft=1 --TestSource=EMBED --DevVersat=1 pc Generated
#

import sys
import os
import glob
import codecs
import argparse
import subprocess as sp
import hashlib
import json
import shutil
from enum import Enum, auto

from versai.codegen.codegen import CG_GenerateDebugInference

# Constants
FOLDER_NAME = "../versat_ai_V0.8.0"
SPEC_NAME = "versatSpec.txt"


# Enums
class TestType(Enum):
    PC_EMUL = auto()
    SIM_RUN = auto()
    FPGA_RUN = auto()
    ONLY_GEN = auto()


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

anyNonZeroReturn = False
firstErrorCommand = ""


def RunCommand(command, canFail=False):
    global anyNonZeroReturn, firstErrorCommand
    if anyNonZeroReturn:
        return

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

    if returnCode != 0 and not canFail:
        if anyNonZeroReturn == False:
            firstErrorCommand = command
        anyNonZeroReturn = True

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
    allCommands = ["gen", "pc", "sim"]
    parser.add_argument("command", choices=allCommands)
    parser.add_argument("--VCD", nargs="?", const="1")
    parser.add_argument("--CheckResult", nargs="?", const="1")
    parser.add_argument("--Profile", nargs="?", const="0")
    parser.add_argument("--FixedSoft", nargs="?", const="0")
    parser.add_argument("--DevVersat", nargs="?", const="0")
    parser.add_argument("--SkipOnnx", nargs="?", const="0")
    parser.add_argument(
        "--TestSource", choices=["TRANSFER", "EMBED"], nargs="?", const="TRANSFER"
    )
    parser.add_argument("TestName")
    arguments = parser.parse_args()

    print(arguments)

    previousRun = GetExistingRunInfo()
    specHash = GetHash(SPEC_NAME)

    #
    # Unpack arguments
    #
    testSource = None
    checkResult = None
    testProfile = None
    fixedSoft = None
    testType = None
    devVersat = False
    skipOnnx = False
    skipClean = False
    exitAfterGen = False

    createVCD = arguments.VCD == "1"

    if arguments.command == "pc":
        testType = TestType.PC_EMUL
    if arguments.command == "sim":
        testType = TestType.SIM_RUN
    if arguments.command == "gen":
        testType = TestType.ONLY_GEN
        exitAfterGen = True

    #
    if testType == TestType.ONLY_GEN:
        skipClean = True

    if arguments.TestSource == "TRANSFER":
        testSource = TestTransferMethod.TRANSFER
    if arguments.TestSource == "EMBED":
        testSource = TestTransferMethod.EMBED_SOURCE_FILE

    if arguments.CheckResult == "0":
        checkResult = False
    if arguments.CheckResult == "1":
        checkResult = True

    if arguments.Profile == "0":
        testProfile = False
    if arguments.Profile == "1":
        testProfile = True

    if arguments.FixedSoft == "0":
        fixedSoft = False
    if arguments.FixedSoft == "1":
        fixedSoft = True

    if arguments.DevVersat == "1":
        devVersat = True

    if arguments.SkipOnnx == "1":
        skipOnnx = True

    if not testType:
        print("Error, no test type defined")

    testName = arguments.TestName

    #
    # Flag dependencies
    #
    if fixedSoft and testSource != TestTransferMethod.EMBED_SOURCE_FILE:
        print("Error, file transfer method must be EMBED in order to use fixedSoft")
        exit(-1)

    #
    # Clear any previous run (when implementing fast rules need to check this better)
    #
    if not skipClean:
        RunCommand("make clean")
        try:
            shutil.rmtree("build")
        except:
            pass

    try:
        os.mkdir("build")
    except:
        pass

    #
    # Generate test
    #
    RunCommand("make generate-test")

    #
    # Run versat onnx main (generates software files, header files and resources binary files)
    #

    # TODO: We are not properly using the test name to actually generate the test that we want.
    #       Need to move over the logic inside setupTest.py to this part
    cModelPath = "build/Model.pkl"

    if not skipOnnx:
        testLocation = "tests/generated"
        modelName = "model.onnx"
        # runOnnxCmd = f'bash -c "source ../python_env/bin/activate; python3 -m versai.onnx.main {testLocation} {modelName} {binOutputLoc} {srcOutputLoc} {namespaceName} {generatedFixedSoft}"'
        runOnnxCmd = f'bash -c "source ../python_env/bin/activate; python3 -m versai.onnx.main {testLocation} {modelName} {cModelPath}"'
        print(runOnnxCmd)

        # NOTE: We run as command since we need to activate the onnx environment while inside the script
        RunCommand(runOnnxCmd)

    if 1:
        binOutputLoc = "resources"
        srcOutputLoc = "software/src"
        namespaceName = "Generated"
        generatedFixedSoft = fixedSoft

        CG_GenerateDebugInference(
            cModelPath, binOutputLoc, srcOutputLoc, namespaceName, generatedFixedSoft
        )

    if exitAfterGen:
        exit(0)

    #
    # Generate the embedded resource files
    #
    nameIsValid = [False] * 4
    validPaths = []
    names = ["correctOutputs", "inputs", "metamodel", "model"]
    if testSource == TestTransferMethod.EMBED_SOURCE_FILE:
        paths = [os.path.join("resources", f"embed_{name}.o") for name in names]

        for i in range(0, len(names)):
            name = names[i]
            path = paths[i]

            result = -1
            if testType == TestType.PC_EMUL:
                result = RunCommand(
                    f"objcopy --input binary --output elf64-x86-64 --binary-architecture i386:x86-64 resources/{testName}_{name}.bin {path}",
                    True,
                )

            if testType == TestType.SIM_RUN:
                result = RunCommand(
                    f"riscv64-unknown-elf-objcopy -I binary -O elf32-littleriscv -B riscv resources/{testName}_{name}.bin {path}",
                    True,
                )

            if result == 0:
                nameIsValid[i] = True
                validPaths.append(path)

        allObjects = " ".join(validPaths)

        canFail = True
        if len(validPaths) == 0:
            canFail = False

        # We join everything into a single library to facility building process
        RunCommand(f"ar rs resources/embed.a {allObjects}", canFail)
    else:
        RunCommand(f"ar rs resources/embed.a", True)
    RunCommand("cp resources/embed.a software/src")

    #
    # Generate configuration header file (passes arguments and embeds resource binary files)
    #
    with open("software/src/versat_conf.h", "w") as f:
        f.write("#ifndef INCLUDED_VERSAT_CONF\n")
        f.write("#define INCLUDED_VERSAT_CONF\n")
        f.write("\n")

        f.write(
            f"#define TEST_SOURCE_TRANSFER {1 if testSource == TestTransferMethod.TRANSFER else 0}\n"
        )
        f.write(
            f"#define TEST_SOURCE_EMBEDDED {1 if testSource == TestTransferMethod.EMBED_SOURCE_FILE else 0}\n"
        )
        f.write("\n")

        f.write(f"#if TEST_SOURCE_EMBEDDED\n")
        f.write("\n")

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
                    f"static const char _binary_resources_{testName}_{name}_bin_start[] = "
                    + "{0,0,0,0}"
                    + ";\n"
                )
                f.write(
                    f"static const char _binary_resources_{testName}_{name}_bin_size[] = "
                    + "{0,0,0,0}"
                    + ";\n"
                )
            f.write("\n")
        f.write(f"#endif //TEST_SOURCE_EMBEDDED\n")
        f.write("\n")

        f.write(f"#define TEST_CREATE_VCD {1 if createVCD else 0}\n")
        f.write(f"#define TEST_CHECK_RESULT {1 if checkResult else 0}\n")
        f.write(f"#define TEST_PROFILE {1 if testProfile else 0}\n")
        f.write("\n")

        f.write("#endif //INCLUDED_VERSAT_CONF\n")

    #
    # TODO: Right now the only thing missing to remove this command is the logic
    #       that is contained inside versatGenerate.py
    #
    #

    RunCommand(f"make generate-versat USE_DEV_VERSAT={1 if devVersat else 0}")

    if testType == TestType.PC_EMUL:
        RunCommand("make pc-emul-run")

    if testType == TestType.SIM_RUN:
        vcdArg = f"VCD={1 if createVCD else 0}"
        RunCommand(f"make clean sim-run INIT_MEM=1 {vcdArg}")

    StoreRunInfo({})

    if anyNonZeroReturn:
        print("The following command had an error (non zero return):\n")
        print(firstErrorCommand)
