use pgrx::*;

pub static TSV_QUERY_SEARCH_LIST_SIZE: GucSetting<i32> = GucSetting::<i32>::new(100);
pub static TSV_RESORT_SIZE: GucSetting<i32> = GucSetting::<i32>::new(50);
pub static TSV_PARALLEL_FLUSH_INTERVAL: GucSetting<f64> = GucSetting::<f64>::new(0.05);
pub static TSV_PARALLEL_INITIAL_START_NODES_COUNT: GucSetting<i32> = GucSetting::<i32>::new(1024);
pub static TSV_MIN_VECTORS_FOR_PARALLEL_BUILD: GucSetting<i32> = GucSetting::<i32>::new(65536);
pub static TSV_FORCE_PARALLEL_WORKERS: GucSetting<i32> = GucSetting::<i32>::new(-1);

pub fn init() {
    GucRegistry::define_int_guc(
        c"diskann.query_search_list_size",
        c"The size of the search list used in queries",
        c"Higher value increases recall at the cost of speed.",
        &TSV_QUERY_SEARCH_LIST_SIZE,
        1,
        10000,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"diskann.query_rescore",
        c"The number of elements rescored (0 to disable rescoring)",
        c"Rescoring takes the query_rescore number of elements that have the smallest approximate distance, rescores them with the exact distance, returning the closest ones with the exact distance.",
        &TSV_RESORT_SIZE,
        0,
        1000,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_float_guc(
        c"diskann.parallel_flush_interval",
        c"The fraction of total vectors processed before flushing neighbor cache in parallel builds",
        c"Controls how often the neighbor cache is flushed during parallel index builds as a fraction of total vectors (0.0-1.0).",
        &TSV_PARALLEL_FLUSH_INTERVAL,
        0.0,
        1.0,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"diskann.parallel_initial_start_nodes_count",
        c"The number of initial start nodes to process before starting parallel workers",
        c"Determines how many nodes the initializing worker processes before other workers begin. Affects parallel build coordination.",
        &TSV_PARALLEL_INITIAL_START_NODES_COUNT,
        1,
        10000,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"diskann.min_vectors_for_parallel_build",
        c"Minimum number of vectors required to enable parallel building",
        c"If the table has fewer vectors than this threshold, parallel building will be disabled and serial building will be used instead.",
        &TSV_MIN_VECTORS_FOR_PARALLEL_BUILD,
        1,
        i32::MAX,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"diskann.force_parallel_workers",
        c"Force a specific number of parallel workers for index builds",
        c"When set to a positive value, this overrides PostgreSQL's automatic worker count determination. Set to -1 to use automatic determination (default).",
        &TSV_FORCE_PARALLEL_WORKERS,
        -1,
        1024,
        GucContext::Suset,
        GucFlags::default(),
    );
}

#[cfg(test)]
mod tests {
    /// PostgreSQL keeps GUC descriptions by pointer. A `#[pg_test]` runs inside
    /// the statement that loads the library, where they are still valid, so
    /// load it in one statement of a client session and read `pg_settings` in
    /// the next one, the way a pooled backend does.
    #[test]
    fn test_guc_descriptions_outlive_the_loading_statement() {
        pgrx_tests::run_test(
            "test_delete_mock_fn",
            None,
            crate::pg_test::postgresql_conf_options(),
        )
        .unwrap();

        let (mut client, _) = pgrx_tests::client().unwrap();
        let library: String = client
            .query_one(
                "SELECT probin FROM pg_proc WHERE proname = 'diskann_amhandler'",
                &[],
            )
            .unwrap()
            .get(0);
        client.batch_execute(&format!("LOAD '{library}'")).unwrap();

        let settings: Vec<(String, String, String)> = client
            .query(
                "SELECT name, short_desc, extra_desc FROM pg_settings \
                 WHERE name LIKE 'diskann.%' ORDER BY name COLLATE \"C\"",
                &[],
            )
            .unwrap()
            .iter()
            .map(|row| (row.get(0), row.get(1), row.get(2)))
            .collect();

        let expected = [
            (
                "diskann.force_parallel_workers",
                "Force a specific number of parallel workers for index builds",
                "When set to a positive value, this overrides PostgreSQL's automatic worker count determination. Set to -1 to use automatic determination (default).",
            ),
            (
                "diskann.min_vectors_for_parallel_build",
                "Minimum number of vectors required to enable parallel building",
                "If the table has fewer vectors than this threshold, parallel building will be disabled and serial building will be used instead.",
            ),
            (
                "diskann.parallel_flush_interval",
                "The fraction of total vectors processed before flushing neighbor cache in parallel builds",
                "Controls how often the neighbor cache is flushed during parallel index builds as a fraction of total vectors (0.0-1.0).",
            ),
            (
                "diskann.parallel_initial_start_nodes_count",
                "The number of initial start nodes to process before starting parallel workers",
                "Determines how many nodes the initializing worker processes before other workers begin. Affects parallel build coordination.",
            ),
            (
                "diskann.query_rescore",
                "The number of elements rescored (0 to disable rescoring)",
                "Rescoring takes the query_rescore number of elements that have the smallest approximate distance, rescores them with the exact distance, returning the closest ones with the exact distance.",
            ),
            (
                "diskann.query_search_list_size",
                "The size of the search list used in queries",
                "Higher value increases recall at the cost of speed.",
            ),
        ]
        .map(|(name, short_desc, extra_desc)| {
            (
                name.to_string(),
                short_desc.to_string(),
                extra_desc.to_string(),
            )
        });
        assert_eq!(settings, expected);
    }
}
