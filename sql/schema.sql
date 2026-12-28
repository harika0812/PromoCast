-- PromoCast source-data schema, version 2.
-- Intended for an empty, side-by-side schema. This does not alter public or
-- any existing PromoCast tables. Apply only after migration review/approval.

BEGIN;

CREATE SCHEMA promocast_v2;

CREATE TABLE promocast_v2.dim_stores (
    store_nbr INTEGER PRIMARY KEY CHECK (store_nbr > 0),
    city TEXT,
    state TEXT,
    type TEXT,
    cluster INTEGER
);

CREATE TABLE promocast_v2.dim_product_family (
    family TEXT PRIMARY KEY
);

CREATE TABLE promocast_v2.fact_sales (
    source_id BIGINT PRIMARY KEY CHECK (source_id >= 0),
    dataset_split TEXT NOT NULL
        CHECK (dataset_split IN ('train', 'test')),
    date DATE NOT NULL,
    store_nbr INTEGER NOT NULL,
    family TEXT NOT NULL,
    sales NUMERIC,
    onpromotion INTEGER,

    CONSTRAINT uq_fact_sales_split_business_key
        UNIQUE (dataset_split, date, store_nbr, family),
    CONSTRAINT fk_fact_sales_store
        FOREIGN KEY (store_nbr)
        REFERENCES promocast_v2.dim_stores (store_nbr),
    CONSTRAINT fk_fact_sales_family
        FOREIGN KEY (family)
        REFERENCES promocast_v2.dim_product_family (family),
    CONSTRAINT ck_fact_sales_nonnegative
        CHECK (sales IS NULL OR sales >= 0),
    CONSTRAINT ck_fact_sales_split_target
        CHECK (
            (dataset_split = 'train' AND sales IS NOT NULL)
            OR
            (dataset_split = 'test' AND sales IS NULL)
        ),
    CONSTRAINT ck_fact_sales_onpromotion_nonnegative
        CHECK (onpromotion IS NULL OR onpromotion >= 0)
);

CREATE INDEX ix_fact_sales_date_store_family
    ON promocast_v2.fact_sales (date, store_nbr, family);

CREATE INDEX ix_fact_sales_family_date
    ON promocast_v2.fact_sales (family, date);

CREATE TABLE promocast_v2.fact_oil_prices (
    date DATE PRIMARY KEY,
    dcoilwtico NUMERIC
);

CREATE TABLE promocast_v2.holiday_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_file_sha256 CHAR(64) NOT NULL
        CHECK (source_file_sha256 ~ '^[0-9a-f]{64}$'),
    source_row_number BIGINT NOT NULL CHECK (source_row_number > 0),
    date DATE NOT NULL,
    type TEXT,
    locale TEXT NOT NULL
        CHECK (locale IN ('National', 'Regional', 'Local')),
    locale_name TEXT NOT NULL,
    description TEXT,
    transferred BOOLEAN NOT NULL,

    CONSTRAINT uq_holiday_source_row
        UNIQUE (source_file_sha256, source_row_number)
);

COMMENT ON COLUMN promocast_v2.holiday_events.source_row_number IS
    'One-based CSV data row number, excluding the header.';

COMMENT ON COLUMN promocast_v2.holiday_events.transferred IS
    'Preserved source status; do not collapse into an ordinary holiday flag.';

CREATE TABLE promocast_v2.store_holiday_mapping (
    store_nbr INTEGER NOT NULL,
    event_id BIGINT NOT NULL,

    PRIMARY KEY (store_nbr, event_id),
    CONSTRAINT fk_store_holiday_store
        FOREIGN KEY (store_nbr)
        REFERENCES promocast_v2.dim_stores (store_nbr),
    CONSTRAINT fk_store_holiday_event
        FOREIGN KEY (event_id)
        REFERENCES promocast_v2.holiday_events (event_id)
);

CREATE INDEX ix_store_holiday_event
    ON promocast_v2.store_holiday_mapping (event_id);

CREATE TABLE promocast_v2.fact_transactions (
    date DATE NOT NULL,
    store_nbr INTEGER NOT NULL,
    transactions INTEGER,

    PRIMARY KEY (date, store_nbr),
    CONSTRAINT fk_fact_transactions_store
        FOREIGN KEY (store_nbr)
        REFERENCES promocast_v2.dim_stores (store_nbr),
    CONSTRAINT ck_fact_transactions_nonnegative
        CHECK (transactions IS NULL OR transactions >= 0)
);

COMMIT;
