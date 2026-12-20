"""Run the unmodified scripts/datagen/generate.py for the group's v4 task (Group2-ToyBlocksCollection-v4).

generate.py only knows three task ids; this adds the v4 id to its table at run time, with the same state machine
as the original toy blocks task. All flags are those of generate.py. Run from the repo root in the simulator env.
"""
import importlib.util, os, sys, traceback

if __name__ == "__main__":
    path = os.path.abspath("scripts/datagen/generate.py")
    sys.argv = [path] + sys.argv[1:]
    sys.path[0] = os.path.dirname(path)
    spec = importlib.util.spec_from_file_location("generate_course", path)
    gen = importlib.util.module_from_spec(spec)
    sys.modules["generate_course"] = gen
    spec.loader.exec_module(gen)  # parses the flags and starts Isaac Sim, as when run directly
    from simulator.tasks.toy_blocks_collection.toy_blocks_collection_v4_env_cfg import TASK_ID
    gen.TASK_REGISTRY[TASK_ID] = gen.TASK_REGISTRY["HCIS-ToyBlocksCollection-SingleArm-v0"]
    try:
        gen.main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
