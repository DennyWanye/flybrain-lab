import argparse
from .server import serve


def main():
    parser = argparse.ArgumentParser(description="Ground marker observation: never sends aircraft commands")
    sub = parser.add_subparsers(dest="mode", required=True)
    relay = sub.add_parser("relay", help="Mac browser camera relay; Python standard library only")
    relay.add_argument("--backend", default="http://127.0.0.1:18771")
    relay.add_argument("--port", type=int, default=8772)
    worker = sub.add_parser("backend", help="DGX CPU vision, isolated from flight and policy runtime")
    worker.add_argument("--output", required=True)
    worker.add_argument("--port", type=int, default=8771)
    worker.add_argument("--marker-m", type=float, default=.05)
    worker.add_argument("--calibration")
    args = parser.parse_args()
    if args.mode == "relay":
        serve(args.port, backend=args.backend)
    else:
        from .vision import GroundVision
        serve(args.port, vision=GroundVision(args.output, args.marker_m, args.calibration))


if __name__ == "__main__":
    main()
