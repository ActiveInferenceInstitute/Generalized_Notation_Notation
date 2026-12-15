# Run the installed model-record reader

## Generate the record

Run the module with the selected Python and keep stdout, stderr, and the exit status. The documented compliant model in GNN is `input/gnn_files/discrete/simple_mdp.md`. The packaged-schema examples provide `examples/model_records/incomplete.md`.

```sh
python -m gnn.model_record /path/to/model.md > model.json
```

A compliant readable model returns exit 0. An incomplete readable model returns exit 1 and carries its original byte digest and validation errors. An unreadable path returns exit 1 with `status: error` and an error object. Exercise all three outcomes. Use the error type to classify failures because the message can include machine-specific paths.

## Verify the contract and source

1. Read the installed reader's capability manifest. When `contracts.model_record_schema_id` is advertised, load `gnn.model_record.model_record_schema()` from that same distribution, match its `$id` to the advertised value, and validate the two readable records with a Draft 2020-12 JSON Schema validator. Check the unreadable response as its own error shape. The v6.0.0 reader already produces versioned model records. Treat the packaged schema as unavailable if a selected build does not advertise it.
2. Independently measure the source byte length and SHA-256. Match both to `source.bytes` and `source.sha256` with its `sha256:` prefix. Read `parse.success`, `compliance.valid`, and `typecheck.valid` independently. Require passing values, `compliant: true`, and a supported extraction schema before admitting a record to the next operation.
3. Inspect the fields the application actually consumes, including `model_kinds`, `extraction_errors`, dimension and matrix provenance, and the original transition order. Preserve the source record when canonicalizing a tensor. For numerical acceptance, use the same-trace checks in `aii-compare-inference`.

For a packaged qualification, run outside the GNN checkout and inspect `gnn.model_record.__file__` to confirm the installed module produced the record. When testing a VCS installation, repeat with an explicitly selected source checkout on `PYTHONPATH` and verify the source reader does not acquire the installed distribution's commit. Record the wheel digest, installation mode, Python version, selected reader revision, and individual fixture verdicts. [Reader interface](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/docs/development/interop_api.md) · [Packaged schema and examples](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/f6e09960b6ff855437989a323b17f25b74f4d0d9/examples/model_records/README.md)

## Refuse a record from another input

Generate a valid record for a fixture, then pair it with a different source file of the same name. The record schema can pass while the source digest fails. Recompute the digest from the original source bytes before admitting typed fields. Preserve both byte identities and explicitly hold the extraction when they differ.

## Separate a typed result from a usable extraction

Record the input readability and source hash first. Then check the advertised schema, compliance outcome, type-check result, and axis declarations required by the consuming application. If a compliant record omits an optional field the consumer requires, report the observed compliance and that consumer's incomplete input separately. Repeat the extraction against the exact same model bytes when comparing reader installations.
