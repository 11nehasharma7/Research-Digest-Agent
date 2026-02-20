"""
Research Digest Agent - Main Entry Point
"""
import argparse
import sys
from src.agent import ResearchDigestAgent


def main():
    parser = argparse.ArgumentParser(description="Research Digest Agent")
    parser.add_argument(
        "--urls", nargs="+", help="List of URLs to process"
    )
    parser.add_argument(
        "--folder", type=str, help="Path to folder containing local .txt or .html files"
    )
    parser.add_argument(
        "--topic", type=str, default="Research Summary", help="Topic label for the digest"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Directory for output files"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.6,
        help="Similarity threshold for deduplication (0.0–1.0)"
    )
    args = parser.parse_args()

    if not args.urls and not args.folder:
        print("Error: Provide --urls or --folder as input source.")
        parser.print_help()
        sys.exit(1)

    agent = ResearchDigestAgent(
        topic=args.topic,
        output_dir=args.output_dir,
        similarity_threshold=args.threshold,
    )

    if args.urls:
        agent.load_from_urls(args.urls)
    elif args.folder:
        agent.load_from_folder(args.folder)

    agent.run()
    print(f"\n✅ Done! Outputs written to: {args.output_dir}/")
    print(f"   - {args.output_dir}/digest.md")
    print(f"   - {args.output_dir}/sources.json")


if __name__ == "__main__":
    main()
