"""Data ingestion module supporting batch and streaming pipelines."""
import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Iterator, AsyncIterator
from pathlib import Path
from datetime import datetime
import json
import asyncio

import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class DataSchema(BaseModel):
    """Schema for input data validation."""
    
    user_id: str = Field(..., description="Unique user identifier")
    item_id: str = Field(..., description="Unique item identifier")
    timestamp: datetime = Field(..., description="Event timestamp")
    event_type: str = Field(..., description="Type of user event")
    features: Dict[str, Any] = Field(default_factory=dict, description="Event features")
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "user_123",
                "item_id": "item_456",
                "timestamp": "2024-01-01T12:00:00Z",
                "event_type": "click",
                "features": {"session_id": "abc123", "device": "mobile"}
            }
        }


class DataSource(ABC):
    """Abstract base class for data sources."""
    
    @abstractmethod
    def read(self) -> pd.DataFrame:
        """Read data from source."""
        pass
    
    @abstractmethod
    def validate(self, df: pd.DataFrame) -> bool:
        """Validate data schema."""
        pass


class BatchDataSource(DataSource):
    """Batch data source for ETL pipelines."""
    
    def __init__(
        self,
        source_path: str,
        file_format: str = "parquet",
        chunk_size: Optional[int] = None
    ):
        self.source_path = Path(source_path)
        self.file_format = file_format
        self.chunk_size = chunk_size
        logger.info(f"Initialized BatchDataSource: {source_path}")
    
    def read(self) -> pd.DataFrame:
        """Read batch data from file system or cloud storage."""
        logger.info(f"Reading batch data from {self.source_path}")
        
        if self.file_format == "parquet":
            df = pd.read_parquet(self.source_path)
        elif self.file_format == "csv":
            df = pd.read_csv(self.source_path, chunksize=self.chunk_size)
        elif self.file_format == "json":
            df = pd.read_json(self.source_path, lines=True)
        else:
            raise ValueError(f"Unsupported file format: {self.file_format}")
        
        logger.info(f"Read {len(df)} records from batch source")
        return df
    
    def read_chunks(self) -> Iterator[pd.DataFrame]:
        """Read data in chunks for memory efficiency."""
        if self.file_format == "csv" and self.chunk_size:
            for chunk in pd.read_csv(self.source_path, chunksize=self.chunk_size):
                yield chunk
        else:
            yield self.read()
    
    def validate(self, df: pd.DataFrame) -> bool:
        """Validate batch data schema."""
        required_columns = {"user_id", "item_id", "timestamp", "event_type"}
        missing = required_columns - set(df.columns)
        if missing:
            logger.error(f"Missing required columns: {missing}")
            return False
        logger.info("Batch data schema validation passed")
        return True


class StreamingDataSource(DataSource):
    """Streaming data source using Kafka."""
    
    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        consumer_group: str,
        auto_offset_reset: str = "latest"
    ):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.consumer_group = consumer_group
        self.auto_offset_reset = auto_offset_reset
        self._consumer = None
        logger.info(f"Initialized StreamingDataSource: topic={topic}")
    
    def _get_consumer(self):
        """Lazy initialization of Kafka consumer."""
        if self._consumer is None:
            try:
                from kafka import KafkaConsumer
                self._consumer = KafkaConsumer(
                    self.topic,
                    bootstrap_servers=self.bootstrap_servers,
                    group_id=self.consumer_group,
                    auto_offset_reset=self.auto_offset_reset,
                    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                    enable_auto_commit=True,
                )
            except ImportError:
                logger.warning("kafka-python not installed, using mock consumer")
                self._consumer = MockKafkaConsumer()
        return self._consumer
    
    def read(self) -> pd.DataFrame:
        """Read a batch of messages from stream."""
        consumer = self._get_consumer()
        messages = []
        
        try:
            for message in consumer:
                messages.append(message.value)
                if len(messages) >= 100:  # Batch size
                    break
        except Exception as e:
            logger.error(f"Error reading from Kafka: {e}")
        
        if not messages:
            return pd.DataFrame()
        
        df = pd.json_normalize(messages)
        logger.info(f"Read {len(df)} records from stream")
        return df
    
    async def read_stream(self) -> AsyncIterator[Dict[str, Any]]:
        """Async iterator for continuous stream reading."""
        consumer = self._get_consumer()
        
        try:
            for message in consumer:
                yield message.value
                await asyncio.sleep(0)  # Yield control to event loop
        except Exception as e:
            logger.error(f"Stream error: {e}")
            raise
    
    def validate(self, df: pd.DataFrame) -> bool:
        """Validate streaming data schema."""
        if df.empty:
            return False
        
        required_columns = {"user_id", "item_id", "timestamp", "event_type"}
        missing = required_columns - set(df.columns)
        if missing:
            logger.error(f"Missing required columns in stream: {missing}")
            return False
        
        # Check timestamp is recent (within last hour)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            age = datetime.now() - df["timestamp"].max()
            if age.total_seconds() > 3600:
                logger.warning(f"Stream data is stale: {age}")
        
        return True


class MockKafkaConsumer:
    """Mock Kafka consumer for testing."""
    
    def __init__(self):
        self.messages = []
    
    def __iter__(self):
        return self
    
    def __next__(self):
        import time
        mock_msg = type('MockMessage', (), {
            'value': {
                'user_id': f'user_{int(time.time())}',
                'item_id': 'item_123',
                'timestamp': datetime.now().isoformat(),
                'event_type': 'click',
                'features': {}
            }
        })()
        return mock_msg


class DataSink(ABC):
    """Abstract base class for data sinks."""
    
    @abstractmethod
    def write(self, df: pd.DataFrame) -> None:
        """Write data to sink."""
        pass


class BatchDataSink(DataSink):
    """Batch data sink for processed data."""
    
    def __init__(
        self,
        output_path: str,
        file_format: str = "parquet",
        partition_by: Optional[list] = None
    ):
        self.output_path = Path(output_path)
        self.file_format = file_format
        self.partition_by = partition_by
        self.output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initialized BatchDataSink: {output_path}")
    
    def write(self, df: pd.DataFrame) -> None:
        """Write batch data to file system."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if self.partition_by:
            # Partitioned write
            for partition_value, group_df in df.groupby(self.partition_by[0]):
                partition_path = self.output_path / f"{self.partition_by[0]}={partition_value}"
                partition_path.mkdir(parents=True, exist_ok=True)
                self._write_file(group_df, partition_path / f"data_{timestamp}")
        else:
            self._write_file(df, self.output_path / f"data_{timestamp}")
        
        logger.info(f"Wrote {len(df)} records to {self.output_path}")
    
    def _write_file(self, df: pd.DataFrame, path: Path) -> None:
        """Write data to file."""
        if self.file_format == "parquet":
            df.to_parquet(path.with_suffix(".parquet"), index=False)
        elif self.file_format == "csv":
            df.to_csv(path.with_suffix(".csv"), index=False)
        elif self.file_format == "json":
            df.to_json(path.with_suffix(".json"), orient="records", lines=True)


class StreamingDataSink(DataSink):
    """Streaming data sink using Kafka."""
    
    def __init__(
        self,
        bootstrap_servers: str,
        topic: str
    ):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._producer = None
        logger.info(f"Initialized StreamingDataSink: topic={topic}")
    
    def _get_producer(self):
        """Lazy initialization of Kafka producer."""
        if self._producer is None:
            try:
                from kafka import KafkaProducer
                self._producer = KafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    value_serializer=lambda x: json.dumps(x).encode('utf-8'),
                )
            except ImportError:
                logger.warning("kafka-python not installed, using mock producer")
                self._producer = MockKafkaProducer()
        return self._producer
    
    def write(self, df: pd.DataFrame) -> None:
        """Write records to Kafka stream."""
        producer = self._get_producer()
        
        for _, row in df.iterrows():
            record = row.to_dict()
            producer.send(self.topic, value=record)
        
        producer.flush()
        logger.info(f"Wrote {len(df)} records to stream")
    
    async def write_async(self, df: pd.DataFrame) -> None:
        """Async write to stream."""
        # In production, use aiokafka for true async
        self.write(df)
        await asyncio.sleep(0)


class MockKafkaProducer:
    """Mock Kafka producer for testing."""
    
    def send(self, topic, value):
        pass
    
    def flush(self):
        pass
