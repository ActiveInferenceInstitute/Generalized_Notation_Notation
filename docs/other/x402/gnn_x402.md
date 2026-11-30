# x402 and GNN

[x402](https://www.x402.org/) is an open payment protocol, introduced by
Coinbase, that uses the HTTP `402 Payment Required` status code to settle
stablecoin payments directly over HTTP. Coinbase's launch announcement is
available at
<https://www.coinbase.com/developer-platform/discover/launches/x402>.

GNN specifies the generative models of agents and services. A GNN-specified
agent or service can sit behind an x402-protected endpoint, so that requests to
it carry a payment and its use is metered per call. This directory's
[README](README.md), [AGENTS.md](AGENTS.md) and [SPEC.md](SPEC.md) describe the
integration surface. Read the announcement and the protocol specification at
their sources; this repository does not reproduce them.
