"""Main entry point for data ingestion pipelines."""
import logging
import asyncio
from typing import Optional
import argparse

from src.config import settings, pipeline_settings
from src.ingestion.data_sources import (
    BatchDataSource, BatchDataSink,
    StreamingDataSource, StreamingDataSink
)
from src.ingestion.etl_pipeline import (
    ETLPipeline, StreamingETLPipeline,
    DataValidator, DataCleaner, FeatureExtractor
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_batch_pipeline(
    source_path: Optional[str] = None,
    output_path: Optional[str] = None,
    file_format: str = "parquet"
) -> dict:
    """
    Run batch ETL pipeline.
    
    Args:
        source_path: Path to source data
        output_path: Path for processed output
        file_format: Source file format (parquet, csv, json)
    
    Returns:
        Pipeline execution metrics
    """
    logger.info("Starting batch pipeline...")
    
    source_path = source_path or f"{settings.data_raw_path}/data.{file_format}"
    output_path = output_path or settings.data_processed_path
    
    # Initialize components
    source = BatchDataSource(source_path, file_format=file_format)
    sink = BatchDataSink(output_path, file_format=file_format)
    
    validator = DataValidator(
        null_threshold=0.5,
        duplicate_check=True,
        schema_check=True
    )
    
    cleaner = DataCleaner(
        fill_numerical="median",
        fill_categorical="unknown",
        remove_outliers=True
    )
    
    feature_extractor = FeatureExtractor(
        categorical_features=pipeline_settings.categorical_features,
        numerical_features=pipeline_settings.numerical_features,
        embedding_dim=pipeline_settings.embedding_dim
    )
    
    # Create and run pipeline
    pipeline = ETLPipeline(
        source=source,
        sink=sink,
        validator=validator,
        cleaner=cleaner,
        feature_extractor=feature_extractor
    )
    
    metrics = pipeline.run()
    logger.info(f"Batch pipeline completed: {metrics}")
    
    return metrics


async def run_streaming_pipeline(
    bootstrap_servers: Optional[str] = None,
    input_topic: Optional[str] = None,
    output_topic: Optional[str] = None
) -> None:
    """
    Run streaming ETL pipeline.
    
    Args:
        bootstrap_servers: Kafka bootstrap servers
        input_topic: Input Kafka topic
        output_topic: Output Kafka topic
    """
    logger.info("Starting streaming pipeline...")
    
    bootstrap_servers = bootstrap_servers or settings.kafka_bootstrap_servers
    input_topic = input_topic or settings.kafka_input_topic
    output_topic = output_topic or settings.kafka_output_topic
    
    # Initialize components
    source = StreamingDataSource(
        bootstrap_servers=bootstrap_servers,
        topic=input_topic,
        consumer_group=settings.kafka_consumer_group
    )
    
    sink = StreamingDataSink(
        bootstrap_servers=bootstrap_servers,
        topic=output_topic
    )
    
    cleaner = DataCleaner()
    feature_extractor = FeatureExtractor(
        categorical_features=pipeline_settings.categorical_features,
        numerical_features=pipeline_settings.numerical_features
    )
    
    # Create and run streaming pipeline
    pipeline = StreamingETLPipeline(
        source=source,
        sink=sink,
        cleaner=cleaner,
        feature_extractor=feature_extractor,
        window_size=pipeline_settings.streaming_window_size
    )
    
    try:
        await pipeline.start()
    except KeyboardInterrupt:
        logger.info("Stopping streaming pipeline...")
        pipeline.stop()


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="ML Recommendation Data Ingestion")
    subparsers = parser.add_subparsers(dest="command", help="Pipeline type")
    
    # Batch pipeline command
    batch_parser = subparsers.add_parser("batch", help="Run batch pipeline")
    batch_parser.add_argument("--source", type=str, help="Source data path")
    batch_parser.add_argument("--output", type=str, help="Output path")
    batch_parser.add_argument("--format", type=str, default="parquet",
                             help="File format (parquet, csv, json)")
    
    # Streaming pipeline command
    stream_parser = subparsers.add_parser("stream", help="Run streaming pipeline")
    stream_parser.add_argument("--bootstrap-servers", type=str, help="Kafka bootstrap servers")
    stream_parser.add_argument("--input-topic", type=str, help="Input topic")
    stream_parser.add_argument("--output-topic", type=str, help="Output topic")
    
    args = parser.parse_args()
    
    if args.command == "batch":
        run_batch_pipeline(
            source_path=args.source,
            output_path=args.output,
            file_format=args.format
        )
    elif args.command == "stream":
        asyncio.run(run_streaming_pipeline(
            bootstrap_servers=args.bootstrap_servers,
            input_topic=args.input_topic,
            output_topic=args.output_topic
        ))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
