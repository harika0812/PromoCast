CREATE TABLE public.dim_stores (
	store_nbr int4 NOT NULL,
	city varchar(100) NULL,
	state varchar(100) NULL,
	type varchar(10) NULL,
	cluster int4 NULL,
	CONSTRAINT dim_stores_pkey PRIMARY KEY (store_nbr)
)