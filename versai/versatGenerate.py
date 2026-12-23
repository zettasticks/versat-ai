import os
import sys
import shutil
import subprocess as sp
import codecs
import pprint
import time


def RunVersat(
    versat_spec,
    versat_top,
    versat_extra,
    build_dir,
    axi_data_w,
    debug_path,
    extra,
    useDevVersat,
):
    versatExeName = "versat"
    if useDevVersat:
        print("Using dev versat")
        versatExeName = os.path.join(os.path.expandvars("$VERSAT_DEV_PATH"), "versat")

    versat_args = [
        versatExeName,
        os.path.realpath(versat_spec),
        f"-b{axi_data_w}",
        "--profile",
        "--debug",
        "-p",
        "csrs_",
        "-t",
        versat_top,
        "-u",
        os.path.realpath("./hardware/units"),
        "-o",
        os.path.realpath(
            os.path.join(build_dir, "hardware", "src")
        ),  # Output hardware files
        "-O",
        os.path.realpath(os.path.join(build_dir, "software")),
        "-g",
        os.path.realpath("../debug"),  # Output software files
    ]

    if debug_path:
        versat_args = versat_args + ["-g", debug_path]

    if versat_extra:
        versat_args = versat_args + ["-u", versat_extra]

    if extra:
        versat_args += extra

    print(*versat_args, "\n", file=sys.stderr)
    result = sp.run(versat_args, capture_output=True, encoding="utf-8")

    returnCode = result.returncode
    output = result.stdout
    errorOutput = result.stderr

    print(output, file=sys.stderr)
    print(errorOutput, file=sys.stderr)

    if returnCode != 0:
        print(f"Failed to generate accelerator {returnCode}\n", file=sys.stderr)
        exit(returnCode)

    lines = output.split("\n")

    return lines


if __name__ == "__main__":
    # print(sys.argv)

    extra = sys.argv[1:]

    useDevVersat = False
    axi_data_w = 32
    toRemove = []
    for i, ex in enumerate(extra):
        if "AXI_DATA_W=" in ex:
            axi_data_w = int(ex[len("AXI_DATA_W=") :])
            toRemove = [i] + toRemove
        if "USE_DEV_VERSAT=" in ex:
            value = int(ex[len("USE_DEV_VERSAT=") :])
            if value == 1:
                useDevVersat = True
            toRemove = [i] + toRemove

    for index in toRemove:
        del extra[index]

    try:
        output = RunVersat(
            "./versatSpec.txt",
            "Final",
            None,
            "./submodules/iob_versat",
            axi_data_w,
            None,
            extra,
            useDevVersat,
        )
    except Exception as e:
        print("Failed to generate Versat:")
        print(e)
        sys.exit(-1)

    try:
        os.mkdir("./submodules/iob_versat/software/src/")
    except FileExistsError:
        pass  # Nothing if dir already exists
