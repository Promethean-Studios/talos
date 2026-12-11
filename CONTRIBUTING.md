# Contributing to Talos

**Promethean Studios (PRMTH)**  
**Project:** Talos  
**Document:** CONTRIBUTING.md

<img width="814" height="299" alt="Screenshot 2026-12-10 11 30 24 PM" src="https://github.com/user-attachments/assets/b3ad0726-1802-4eda-acdf-92794b04a72f" />


Thank you for your interest in contributing to Talos.

Talos is an open-source project developed by Promethean Studios. It encompasses a family of language models, their training and inference infrastructure, and Dynamic Data Management (DDM).

Contributions are welcome from developers, researchers, infrastructure engineers, and community members.

All contributions must respect the project's engineering standards, architectural direction, and commitment to reproducible research.

---

## 1. Contribution Principles

All contributors are expected to follow these principles:

- **Correctness over convenience:** Implementations must behave as documented and pass relevant tests.
- **Reproducibility:** Experimental results must be reproducible and supported by verifiable evidence.
- **Transparency:** Performance claims must distinguish measured results from estimates and theoretical projections.
- **Maintainability:** Contributions should improve the project without introducing unnecessary complexity.
- **Security:** All contributions must comply with the repository's security policy.
- **Compatibility:** Changes should preserve existing functionality unless a breaking change is explicitly justified.
- **Scientific integrity:** Benchmarks and research findings must not be manipulated or selectively presented.

Contributions should solve identifiable problems or provide measurable improvements.

## 2. Areas of Contribution

Contributions may target any supported component of the Talos project.

### 2.1 Talos Models

Contributions involving model architecture, training, and inference are welcome.

Examples include:

- Model architecture improvements.
- Attention mechanism optimizations.
- Training stability and numerical correctness.
- Tokenization and vocabulary improvements.
- Inference performance.
- Checkpoint management.
- Model evaluation.
- Reproducibility improvements.

Architectural changes must include technical justification and appropriate validation.

### 2.2 TalosDDM

TalosDDM contributions focus on Dynamic Data Management and improving data efficiency across supported hardware.

Examples include:

- KV cache management.
- Memory allocation and optimization.
- Memory-tier management.
- GPU-to-host memory transfers.
- Storage and cache management.
- Compression and decompression.
- Memory utilization improvements.
- Data integrity and recovery.
- DDM benchmarking and profiling.

Performance claims must include baseline comparisons and clearly documented experimental conditions.

An optimization that reduces memory consumption while significantly degrading throughput must document both effects.

### 2.3 Training Infrastructure

Contributions may improve:

- Training pipelines.
- Hardware compatibility.
- Checkpoint recovery.
- Experiment tracking.
- Distributed execution.
- Resource management.
- Dataset ingestion.
- Training reproducibility.

Changes must not silently alter established training configurations or experiment results.

### 2.4 Documentation and Research

Non-code contributions are also encouraged.

Examples include:

- Technical documentation.
- Architecture specifications.
- Research summaries.
- Benchmark reports.
- Hardware compatibility reports.
- Tutorials.
- Reproducibility instructions.
- Bug reports and technical investigations.

Research contributions must distinguish verified findings from hypotheses.

## 3. Before Contributing

Before starting work:

1. Review existing documentation.
2. Search existing issues and pull requests for related work.
3. Identify the component affected by your proposed change.
4. Confirm that the contribution aligns with the project's architecture.
5. Open an issue or discussion for substantial architectural changes.

Small documentation fixes, isolated bug fixes, and straightforward test improvements generally do not require prior approval.

Substantial architectural changes should be discussed before implementation to avoid duplicated work or incompatible design decisions.

## 4. Development Standards

### 4.1 Code Quality

Contributed code must:

- Follow the conventions established by the affected module.
- Use clear and descriptive naming.
- Avoid unnecessary dependencies.
- Handle errors explicitly.
- Validate external inputs.
- Avoid unexplained hardcoded values.
- Include appropriate documentation.
- Avoid introducing dead code or unused abstractions.

Existing project conventions take precedence over introducing a competing style.

### 4.2 Testing

Every code contribution must include appropriate testing.

Depending on the change, this may include:

- Unit tests.
- Integration tests.
- Regression tests.
- Architecture validation.
- Training tests.
- Inference tests.
- Hardware-specific tests.
- Performance benchmarks.

Tests must verify actual behavior rather than simply confirming that code executes.

Contributors must disclose tests that could not be executed because of unavailable hardware or infrastructure.

### 4.3 Performance Changes

Performance improvements must be demonstrated through measurable results.

Benchmark submissions should include:

- Hardware specifications.
- Software and dependency versions.
- Relevant configuration settings.
- Baseline measurements.
- Modified implementation measurements.
- Number of repetitions.
- Measurement methodology.
- Relevant environmental limitations.

Performance claims must not rely exclusively on theoretical estimates.

Memory usage, throughput, latency, and computational overhead should be reported separately when relevant.

## 5. DDM-Specific Contribution Requirements

TalosDDM is subject to additional evaluation requirements.

DDM contributions must document:

- The optimization being introduced.
- The mechanism responsible for the improvement.
- The baseline implementation.
- Memory consumption before and after the change.
- Throughput and latency effects.
- Hardware and workload conditions.
- Known limitations and trade-offs.

Changes involving memory movement, cache management, or persistent storage must include appropriate integrity and isolation tests.

An optimization must not be considered successful solely because it reduces memory consumption.

The overall trade-off must be evaluated.

## 6. Pull Request Requirements

All code contributions must be submitted through a pull request unless an authorized maintainer specifies otherwise.

Pull requests should:

- Have a descriptive title.
- Explain the problem being addressed.
- Describe the implementation.
- Identify affected components.
- Reference related issues where applicable.
- Include relevant tests and benchmark results.
- Document compatibility implications.
- Identify known limitations.

Pull requests should remain focused on a specific objective.

Unrelated changes should be submitted separately whenever practical.

### Pull Request Review

Maintainers may request:

- Code modifications.
- Additional tests.
- Benchmark evidence.
- Architectural clarification.
- Documentation updates.
- Security review.

A pull request may be rejected if it introduces unnecessary complexity, lacks sufficient validation, conflicts with project direction, or creates unacceptable security or maintenance risks.

Approval does not eliminate the requirement for passing mandatory CI checks.

## 7. Commit Standards

Commits should use descriptive messages that identify the purpose of the change.

Recommended format:

`<type>: <short description>`

Suggested types:

| Type | Purpose |
|---|---|
| feat | New functionality |
| fix | Bug fixes |
| perf | Performance improvements |
| test | Testing changes |
| docs | Documentation |
| refactor | Internal restructuring |
| chore | Maintenance |
| security | Security-related changes |
| research | Research and experimental work |

Example:

`perf: optimize DDM cache allocation`

Commits should represent coherent changes and avoid unrelated modifications.

## 8. Experimental Contributions

Experimental implementations are welcome when they are clearly identified.

Experimental code must:

- Be separated from stable functionality where appropriate.
- Include documentation describing its purpose.
- Identify known limitations.
- Avoid silently changing production defaults.
- Include reproducible testing instructions.
- Distinguish experimental results from established project capabilities.

Experimental results must not be represented as production-ready functionality without appropriate validation.

## 9. Dataset Contributions

Dataset contributions must include:

- Source and provenance.
- Licensing information.
- Collection methodology.
- Data format.
- Relevant preprocessing procedures.
- Known limitations.
- Appropriate validation.

Contributors must have the right to distribute submitted datasets.

Datasets must not contain unauthorized private information, credentials, or malicious executable content.

Large datasets should use the project's established dataset hosting and distribution mechanisms rather than unnecessarily expanding the Git repository.

## 10. Security Requirements

All contributions must comply with the Talos Security Policy.

Contributors must not:

- Commit credentials or private keys.
- Introduce unauthorized data collection.
- Disable security controls without approval.
- Introduce unsafe deserialization.
- Expose sensitive user or training data.
- Introduce unverified executable dependencies.
- Weaken memory isolation or data integrity.

Potential security vulnerabilities must be reported through the repository's designated private reporting mechanism rather than disclosed through ordinary public issues.

## 11. Licensing and Intellectual Property

By submitting a contribution, contributors agree that their submissions may be distributed under the licensing terms applicable to the Talos repository.

Contributors must:

- Have the legal right to submit their contributions.
- Identify third-party code and dependencies.
- Respect existing licenses.
- Avoid submitting copyrighted material without appropriate authorization.
- Disclose relevant licensing restrictions.

Contributions must not introduce licensing incompatibilities with the project.

## 12. Community Conduct

Contributors must maintain professional and constructive communication.

Technical disagreements are expected and should be resolved through evidence, reproducible results, and engineering reasoning.

Harassment, discrimination, deliberate disruption, and abusive behavior are not acceptable.

Maintainers may restrict participation when necessary to protect the project and its contributors.

## 13. Maintainer Responsibilities

Project maintainers are responsible for:

- Reviewing submitted contributions.
- Maintaining architectural consistency.
- Enforcing project standards.
- Managing releases.
- Addressing reported issues.
- Reviewing security-sensitive changes.
- Maintaining documentation.
- Communicating significant project decisions.

Maintainers may request changes or decline contributions that do not meet project requirements.

## 14. Getting Help

For questions about contributing:

- Review the repository documentation.
- Search existing issues and discussions.
- Open an issue for reproducible bugs or technical problems.
- Use discussions for broader architectural and research questions.

Please provide relevant logs, configurations, and reproduction steps when reporting technical issues.

---

## Final Note

Talos is an evolving research and engineering project.

Contributions should strengthen its technical foundations, improve reproducibility, and advance its capabilities without compromising reliability, transparency, or security.

We value contributions that produce measurable improvements and stand up to independent verification.

**Promethean Studios (PRMTH)**  
**Talos — Open-Source AI Research and Development**
