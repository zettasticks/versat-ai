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
from dataclasses import dataclass

from versai.codegen.codegen import CG_GenerateDebugInference

# Constants
FOLDER_NAME = "../versat_ai_V0.8.0"
SPEC_NAME = "versatSpec.txt"


@dataclass
class TestParams:
    testSource = None
    checkResult = None
    testProfile = None
    fixedSoft = None
    testType = None
    devVersat = False
    skipOnnx = False
    skipClean = False
    exitAfterGen = False
    fast = False
    createVCD = False


# Global
t = TestParams()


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


def Clean():
    RunCommand("make clean")
    try:
        shutil.rmtree("build")
    except:
        pass


def MakeDirs():
    try:
        os.mkdir("build")
    except:
        pass


def GenerateTest():
    RunCommand("make generate-test")

def RunOnnx():
    global t
    # TODO: We are not properly using the test name to actually generate the test that we want.
    #       Need to move over the logic inside setupTest.py to this part
    cModelPath = "build/Model.pkl"

    testLocation = "tests/generated"
    modelName = "model.onnx"
    # runOnnxCmd = f'bash -c "source ../python_env/bin/activate; python3 -m versai.onnx.main {testLocation} {modelName} {binOutputLoc} {srcOutputLoc} {namespaceName} {generatedFixedSoft}"'
    runOnnxCmd = f'bash -c "source ../python_env/bin/activate; python3 -m versai.onnx.main {testLocation} {modelName} {cModelPath}"'
    print(runOnnxCmd)

    # NOTE: We run as command since we need to activate the onnx environment while inside the script
    RunCommand(runOnnxCmd)


def GenerateCode():
    global t

    cModelPath = "build/Model.pkl"
    binOutputLoc = "resources"
    srcOutputLoc = "software/src"
    namespaceName = "Generated"
    generatedFixedSoft = t.fixedSoft

    CG_GenerateDebugInference(
        cModelPath, binOutputLoc, srcOutputLoc, namespaceName, generatedFixedSoft
    )

    # Manual handling for coverage sources
    cov_src = "./submodules/VERSAT/hardware/simulation/coverage"
    cov_dst = "./submodules/iob_versat/hardware/simulation/coverage"
    os.makedirs(cov_dst, exist_ok=True)
    shutil.copytree(cov_src, cov_dst, dirs_exist_ok=True)

    # TODO: Parameter handling in here
    axi_data_w = 32
    with open("submodules/iob_versat/iob_versat.py", "w") as f:
        attributes_dict = {
            "generate_hw": True,
            "confs": [
                {
                    "name": "AXI_DATA_W",
                    "type": "P",
                    "val": axi_data_w,
                    "min": "NA",
                    "max": "NA",
                    "descr": "Data bus width",
                },
            ],
            "ports": [
                {
                    "name": "clk_en_rst_s",
                    "signals": {"type": "iob_clk"},
                    "descr": "Clock, clock enable and reset",
                },
                {
                    "name": "axi_out_m",
                    "signals": {
                        "type": "axi",
                        "ID_W": "AXI_ID_W",
                        "ADDR_W": "AXI_ADDR_W",
                        "DATA_W": axi_data_w,
                        "LEN_W": "AXI_LEN_W",
                        "LOCK_W": 1,
                    },
                    "descr": "AXI wires",
                },
            ],
            "wires": [
                {
                    "name": "csr_interface",
                    "descr": "",
                    "signals": [
                        {"name": "interface_w_en_i", "width": 1},
                        {"name": "interface_w_strb_i", "width": 1},
                        {"name": "interface_w_addr_i", "width": 20},
                        {"name": "interface_w_data_i", "width": 32},
                        {"name": "interface_w_ready_o", "width": 1},
                    ],
                }
            ],
            "subblocks": [
                {
                    "core_name": "iob_csrs",
                    "instance_name": "csrs",
                    "instance_description": "Control/Status Registers",
                    "csr_if": "iob",
                    "csrs": [
                        {
                            "name": "csr_interface",
                            "mode": "R",
                            "n_bits": 32,
                            "rst_val": 0,
                            "log2n_items": 20,
                            "descr": "Versat interface",
                        }
                    ],
                    "connect": {
                        "clk_en_rst_s": "clk_en_rst_s",
                        "csr_interface_write_io": "interface",
                    },
                }
            ],
        }

        copy_coverage = r"""
    # manual copy for coverage sources
    if py_params_dict["build_dir"]:
        cov_dir = "hardware/simulation/coverage"
        dst = os.path.join(py_params_dict["build_dir"], cov_dir)
        dst_dir = os.path.dirname(dst)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copytree(f"{os.path.dirname(__file__)}/{cov_dir}", dst, dirs_exist_ok=True)
        # Hack for Nix: Files copied from Nix's py2hwsw package do not contain write permissions
        os.system("chmod -R ug+w " + dst)"""

        f.write(
            f"""import shutil
import os


def setup(py_params_dict):
    expected_axi_data_w = {axi_data_w}

    attributes_dict = {attributes_dict.__repr__()}
{copy_coverage}
    
    return attributes_dict"""
        )


def GenerateResourcesEmbed():
    global t

    nameIsValid = [False] * 4
    validPaths = []
    names = ["correctOutputs", "inputs", "metamodel", "model"]
    if t.testSource == TestTransferMethod.EMBED_SOURCE_FILE:
        paths = [os.path.join("resources", f"embed_{name}.o") for name in names]

        for i in range(0, len(names)):
            name = names[i]
            path = paths[i]

            result = -1
            if t.testType == TestType.PC_EMUL:
                result = RunCommand(
                    f"objcopy --input binary --output elf64-x86-64 --binary-architecture i386:x86-64 resources/{t.testName}_{name}.bin {path}",
                    True,
                )

            if t.testType == TestType.SIM_RUN:
                result = RunCommand(
                    f"riscv64-unknown-elf-objcopy -I binary -O elf32-littleriscv -B riscv resources/{t.testName}_{name}.bin {path}",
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
            f"#define TEST_SOURCE_TRANSFER {1 if t.testSource == TestTransferMethod.TRANSFER else 0}\n"
        )
        f.write(
            f"#define TEST_SOURCE_EMBEDDED {1 if t.testSource == TestTransferMethod.EMBED_SOURCE_FILE else 0}\n"
        )
        f.write("\n")

        f.write(f"#if TEST_SOURCE_EMBEDDED\n")
        f.write("\n")

        for i, name in enumerate(names):
            f.write(
                f"#define _binary_{name}_bin_start _binary_resources_{t.testName}_{name}_bin_start\n"
            )
            f.write(
                f"#define _binary_{name}_bin_size _binary_resources_{t.testName}_{name}_bin_size\n"
            )

            if nameIsValid[i]:
                f.write(
                    f"extern const char _binary_resources_{t.testName}_{name}_bin_start[];\n"
                )
                f.write(
                    f"extern const char _binary_resources_{t.testName}_{name}_bin_size[];\n"
                )
            else:
                f.write(
                    f"static const char _binary_resources_{t.testName}_{name}_bin_start[] = "
                    + "{0,0,0,0}"
                    + ";\n"
                )
                f.write(
                    f"static const char _binary_resources_{t.testName}_{name}_bin_size[] = "
                    + "{0,0,0,0}"
                    + ";\n"
                )
            f.write("\n")
        f.write(f"#endif //TEST_SOURCE_EMBEDDED\n")
        f.write("\n")

        f.write(f"#define TEST_CREATE_VCD {1 if t.createVCD else 0}\n")
        f.write(f"#define TEST_CHECK_RESULT {1 if t.checkResult else 0}\n")
        f.write(f"#define TEST_PROFILE {1 if t.testProfile else 0}\n")
        f.write("\n")

        f.write("#endif //INCLUDED_VERSAT_CONF\n")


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
    parser.add_argument("--Fast", nargs="?", const="0")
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
    t.testName = arguments.TestName
    t.createVCD = arguments.VCD == "1"

    if arguments.command == "pc":
        t.testType = TestType.PC_EMUL
    if arguments.command == "sim":
        t.testType = TestType.SIM_RUN
    if arguments.command == "gen":
        t.testType = TestType.ONLY_GEN
        t.exitAfterGen = True

    if t.testType == TestType.ONLY_GEN:
        t.skipClean = True

    if arguments.TestSource == "TRANSFER":
        t.testSource = TestTransferMethod.TRANSFER
    if arguments.TestSource == "EMBED":
        t.testSource = TestTransferMethod.EMBED_SOURCE_FILE

    if arguments.CheckResult == "0":
        t.checkResult = False
    if arguments.CheckResult == "1":
        t.checkResult = True

    if arguments.Profile == "0":
        t.testProfile = False
    if arguments.Profile == "1":
        t.testProfile = True

    if arguments.FixedSoft == "0":
        t.fixedSoft = False
    if arguments.FixedSoft == "1":
        t.fixedSoft = True

    if arguments.DevVersat == "1":
        t.devVersat = True

    if arguments.SkipOnnx == "1":
        t.skipOnnx = True

    if arguments.Fast == "1":
        t.fast = True

    if not t.testType:
        print("Error, no test type defined")

    #
    # Flag dependencies
    #
    if t.fixedSoft and t.testSource != TestTransferMethod.EMBED_SOURCE_FILE:
        print("Error, file transfer method must be EMBED in order to use fixedSoft")
        exit(-1)

    if t.fast:
        MakeDirs()
        GenerateTest()
        RunOnnx()
        GenerateCode()
        GenerateResourcesEmbed()

        copyPair = [
            ("./software", "../versat_ai_V0.8.0/software"),
            ("./hardware", "../versat_ai_V0.8.0/hardware"),
            ("./submodules/iob_versat/software", "../versat_ai_V0.8.0/software"),
            ("./submodules/iob_versat/hardware", "../versat_ai_V0.8.0/hardware"),
            ("./resources", "../versat_ai_V0.8.0/resources")
        ]

        def CopyIfNewer(srcPath,dstPath):
            srcStat = os.stat(srcPath).st_mtime
            dstStat = None
            try:
                dstStat = os.stat(dstPath).st_mtime
            except:
                pass

            if(dstStat == None or srcStat - dstStat > 1):
                shutil.copy2(srcPath, dstPath)

        for src,dst in copyPair:
            shutil.copytree(src,dst,dirs_exist_ok=True,copy_function=CopyIfNewer)

        RunCommand('nix-shell --run "make fast-pc-no-generate"')

        sys.exit(0)

    if not t.skipClean:
        Clean()
    MakeDirs()
    GenerateTest()
    if not t.skipOnnx:
        RunOnnx()
    GenerateCode()
    if t.exitAfterGen:
        exit(0)
    GenerateResourcesEmbed()

    #
    # TODO: Right now the only thing missing to remove this command is the logic
    #       that is contained inside versatGenerate.py
    # RunCommand(f"make generate-versat USE_DEV_VERSAT={1 if t.devVersat else 0}")

    if t.testType == TestType.PC_EMUL:
        RunCommand("make pc-emul-run")

    if t.testType == TestType.SIM_RUN:
        vcdArg = f"VCD={1 if t.createVCD else 0}"
        RunCommand(f"make sim-run INIT_MEM=1 {vcdArg}")

    StoreRunInfo({})

    if anyNonZeroReturn:
        print("The following command had an error (non zero return):\n")
        print(firstErrorCommand)
