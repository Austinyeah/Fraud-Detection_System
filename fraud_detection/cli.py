"""Command-line interface for training, scoring, and model comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fraud_detection.cases import CaseStore
from fraud_detection.config import DEFAULT_MODEL_NAME, DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE, SUPPORTED_MODELS
from fraud_detection.engine import HybridFraudEngine
from fraud_detection.pipeline import FraudDetectionPipeline, compare_models, load_csv, train_from_csv
from fraud_detection.schema import DataValidationError, validate_claims_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud_detection",
        description="Train and score insurance-claim fraud models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="Validate a claims CSV.")
    validate_parser.add_argument("--data", required=True, help="Path to the input CSV.")
    validate_parser.add_argument(
        "--predict",
        action="store_true",
        help="Validate as unlabeled prediction input (target column optional).",
    )

    train_parser = subparsers.add_parser("train", help="Train a model and write artifacts.")
    train_parser.add_argument("--data", required=True, help="Path to the labeled training CSV.")
    train_parser.add_argument("--output", default="artifacts", help="Directory for model artifacts.")
    train_parser.add_argument("--model", default=DEFAULT_MODEL_NAME, choices=SUPPORTED_MODELS)
    train_parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    train_parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)

    predict_parser = subparsers.add_parser("predict", help="Score a claims CSV with a saved model.")
    predict_parser.add_argument("--model-path", required=True, help="Path to model.joblib.")
    predict_parser.add_argument("--data", required=True, help="Path to the claims CSV to score.")
    predict_parser.add_argument("--output", required=True, help="Path for the prediction CSV.")

    compare_parser = subparsers.add_parser("compare", help="Compare all notebook model families.")
    compare_parser.add_argument("--data", required=True, help="Path to the labeled training CSV.")
    compare_parser.add_argument("--output", default="artifacts/model_comparison.csv")
    compare_parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    compare_parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)

    assess_parser = subparsers.add_parser("assess", help="Run hybrid assessment and open investigation cases.")
    assess_parser.add_argument("--data", required=True, help="Labeled CSV used to fit the hybrid engine.")
    assess_parser.add_argument("--score", help="Optional CSV to score. Defaults to --data.")
    assess_parser.add_argument("--output", default="artifacts/assessments.json")
    assess_parser.add_argument("--model", default=DEFAULT_MODEL_NAME, choices=SUPPORTED_MODELS)
    assess_parser.add_argument("--db", default="data/fraud_ops.db")
    assess_parser.add_argument("--output-dir", default="artifacts")

    serve_parser = subparsers.add_parser("serve", help="Start the authenticated assessment API.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8080)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate":
            frame = load_csv(args.data)
            result = validate_claims_frame(frame, require_target=not args.predict)
            payload = {
                "is_valid": result.is_valid,
                "errors": result.errors,
                "warnings": result.warnings,
            }
            print(json.dumps(payload, indent=2))
            return 0 if result.is_valid else 2

        if args.command == "train":
            result = train_from_csv(
                args.data,
                args.output,
                model_name=args.model,
                test_size=args.test_size,
                random_state=args.random_state,
            )
            print(json.dumps({"model": result.model_name, "test": result.metrics}, indent=2))
            print(f"Wrote artifacts to {Path(args.output).resolve()}")
            return 0

        if args.command == "predict":
            frame = load_csv(args.data)
            pipeline = FraudDetectionPipeline.load(args.model_path)
            predictions = pipeline.predict(frame)
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(output_path, index=False)
            print(f"Wrote {len(predictions)} predictions to {output_path}")
            return 0

        if args.command == "assess":
            train_frame = load_csv(args.data)
            score_frame = load_csv(args.score) if args.score else train_frame
            engine = HybridFraudEngine(model_name=args.model).fit(train_frame)
            engine.save(args.output_dir)
            assessments = engine.assess(score_frame)
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(assessments, indent=2), encoding="utf-8")
            if engine.metrics:
                print(json.dumps({"supervised_holdout": engine.metrics["test"]}, indent=2))
            store = CaseStore(args.db)
            opened = 0
            for assessment in assessments:
                if assessment["risk_category"] in {"HIGH", "MEDIUM"}:
                    store.upsert_case(assessment, actor="cli")
                    opened += 1
            print(f"Assessed {len(assessments)} claims; opened or updated {opened} cases.")
            print(f"Wrote assessments to {output_path}")
            return 0

        if args.command == "serve":
            from fraud_detection.api import create_app

            app = create_app()
            app.run(host=args.host, port=args.port)
            return 0

        if args.command == "compare":
            frame = load_csv(args.data)
            comparison = compare_models(
                frame, test_size=args.test_size, random_state=args.random_state
            )
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            comparison.to_csv(output_path, index=False)
            print(comparison.to_string(index=False))
            print(f"Wrote comparison table to {output_path}")
            return 0
    except (DataValidationError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    parser.error(f"Unknown command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
