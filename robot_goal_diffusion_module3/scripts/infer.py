import argparse

from robot_goal_diffusion_module3.scripts.eval import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--ddim-steps", type=int, default=None)
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.split)

