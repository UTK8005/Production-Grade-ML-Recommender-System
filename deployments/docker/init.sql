-- PostgreSQL initialization script for ML Recommendation System

-- Create extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_stat_statements";

-- Create tables
CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id VARCHAR(255) NOT NULL,
    item_id VARCHAR(255) NOT NULL,
    prediction INTEGER NOT NULL,
    confidence FLOAT NOT NULL,
    probabilities FLOAT[] NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    latency_ms FLOAT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_interactions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id VARCHAR(255) NOT NULL,
    item_id VARCHAR(255) NOT NULL,
    event_type VARCHAR(50) NOT NULL,
    features JSONB,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_versions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    version VARCHAR(50) UNIQUE NOT NULL,
    mlflow_run_id VARCHAR(100),
    metrics JSONB,
    params JSONB,
    is_active BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    created_by VARCHAR(255)
);

CREATE TABLE IF NOT EXISTS drift_reports (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    report_type VARCHAR(50) NOT NULL,
    drift_detected BOOLEAN NOT NULL,
    drifted_columns TEXT[],
    drift_scores JSONB,
    reference_period_start TIMESTAMP WITH TIME ZONE,
    reference_period_end TIMESTAMP WITH TIME ZONE,
    current_period_start TIMESTAMP WITH TIME ZONE,
    current_period_end TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS data_quality_reports (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    quality_score FLOAT NOT NULL,
    row_count INTEGER NOT NULL,
    missing_values JSONB,
    duplicate_count INTEGER,
    outlier_count INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON predictions(user_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_model_version ON predictions(model_version);

CREATE INDEX IF NOT EXISTS idx_user_interactions_user_id ON user_interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_user_interactions_timestamp ON user_interactions(timestamp);
CREATE INDEX IF NOT EXISTS idx_user_interactions_event_type ON user_interactions(event_type);

CREATE INDEX IF NOT EXISTS idx_model_versions_is_active ON model_versions(is_active);

CREATE INDEX IF NOT EXISTS idx_drift_reports_created_at ON drift_reports(created_at);

CREATE INDEX IF NOT EXISTS idx_data_quality_reports_created_at ON data_quality_reports(created_at);

-- Create partitioned table for high-volume predictions (optional)
CREATE TABLE IF NOT EXISTS predictions_partitioned (
    id UUID DEFAULT uuid_generate_v4(),
    user_id VARCHAR(255) NOT NULL,
    item_id VARCHAR(255) NOT NULL,
    prediction INTEGER NOT NULL,
    confidence FLOAT NOT NULL,
    probabilities FLOAT[] NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    latency_ms FLOAT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
) PARTITION BY RANGE (created_at);

-- Create function to update model version active status
CREATE OR REPLACE FUNCTION set_active_model_version()
RETURNS TRIGGER AS $$
BEGIN
    UPDATE model_versions SET is_active = FALSE WHERE id != NEW.id;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Create trigger for active model version
CREATE TRIGGER trg_set_active_model
BEFORE INSERT ON model_versions
FOR EACH ROW
WHEN (NEW.is_active = TRUE)
EXECUTE FUNCTION set_active_model_version();

-- Insert default data
INSERT INTO model_versions (version, is_active, created_by)
VALUES ('1.0.0', TRUE, 'system')
ON CONFLICT (version) DO NOTHING;

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO mluser;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO mluser;
