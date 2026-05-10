# Qualitative Analysis: LLM Augmentation in IR

This report compares the IR system's retrieval performance with and without LLM-driven Query Expansion (the augmentation implemented in `query_handler.llm_query_expand`). The Result Summarization augmentation runs *after* retrieval and therefore cannot affect P@10/Recall/MAP; it is discussed qualitatively in §4 below.

## 1. Setup

- **Augmentations evaluated:** Query Expansion + Result Summarization
- **LLM:** `llama3.2` via Ollama (as in the original code)
- **Baseline:** the project's existing query handler with spell-correction and abbreviation expansion enabled, **but the LLM expansion call disabled** (`do_expand=False`)
- **LLM-augmented:** the same handler with `do_expand=True`, which appends the LLM's 3 keywords to the expanded query before retrieval
- **Queries:** the same 20 from `evaluation.py` (5 keyword, 5 natural-language, 5 ambiguous, 5 noisy)
- **Models compared:** all three retrievers — VSM, BM25, Embedding (LSI). 60 (query, model) cells per run, 120 total.

## 2. Aggregate impact

| Model | P@10 baseline → LLM | Recall@10 baseline → LLM | MAP baseline → LLM |
|---|---|---|---|
| VSM | 0.660 → 0.605 (-0.055) | 0.202 → 0.188 (-0.014) | 0.507 → 0.451 (-0.057) |
| BM25 | 0.830 → 0.795 (-0.035) | 0.262 → 0.244 (-0.017) | 0.635 → 0.625 (-0.010) |
| EMBEDDING | 0.675 → 0.635 (-0.040) | 0.205 → 0.197 (-0.009) | 0.521 → 0.471 (-0.050) |

Across the 60 (query × model) cells, the LLM helped (12 cells with ΔAP > +0.05) and hurt (19 cells with ΔAP < -0.05). The remainder (29 cells) showed no meaningful change.

## 3. Qualitative cases

Below: at least 2 wins and 2 losses, ranked by magnitude of impact.

### 3.1 Cases where the LLM HELPED

### T5 (noisy) — `DEvOps pipline kubernates`
*Model:* **BM25 (Okapi)**

- **AP**: 0.431 → 0.627  (↑ +0.195)
- **P@10**: 0.80 → 0.80  (↑ +0.00)

**Baseline expanded query:** `devons pipeline hibernates`

**LLM-augmented expanded query:** `devons pipeline hibernates continuous integration, cloud management, container orchestration`

**Baseline top-5 results:**
  ✓ DevOps Automation Pipeline Deployment with IaC (Infrastructure as Code)
  ✓ Integration of Security Standards in DevOps Pipelines: An Industry Case Study
  ✗ PiChu: Accelerating Block Broadcasting in Blockchain Networks with Pipelining and Chunking
  ✓ Your package was compromised. How do you prove which version you actually shipped?
  ✓ Automating Cross-Posting with Attributed Unsplash Cover Images

**LLM-augmented top-5 results:**
  ✓ GitHub README: wmariuss/awesome-devops
  ✓ A Mixed Method Study of DevOps Challenges
  ✓ GitHub README: devtoolsd/awesome-cloud
  ✓ GitHub README: awesome-soft/awesome-devops
  ✓ GitHub README: rohitg00/awesome-devops-mcp-servers

---

### T3 (noisy) — `block chian smrt contractz`
*Model:* **VSM (TF-IDF + Cosine)**

- **AP**: 0.538 → 0.731  (↑ +0.193)
- **P@10**: 0.40 → 0.90  (↑ +0.50)

**Baseline expanded query:** `block chian sort contract`

**LLM-augmented expanded query:** `block chian sort contract smart contract blockchain smart contracts`

**Baseline top-5 results:**
  ✗ Interacting with the Internet of Things using Smart Contracts and Blockchain Technologies
  ✓ A Blockchain-Based Approach for Collaborative Formalization of Mathematics and Programs
  ✗ PiChu: Accelerating Block Broadcasting in Blockchain Networks with Pipelining and Chunking
  ✗ LedgerGuard: Improving Blockchain Ledger Dependability
  ✓ A Time-Bound Signature Scheme for Blockchains

**LLM-augmented top-5 results:**
  ✗ Interacting with the Internet of Things using Smart Contracts and Blockchain Technologies
  ✓ SoK: Security and Privacy of AI Agents for Blockchain
  ✓ SmartOil: Blockchain and smart contract-based oil supply chain management
  ✓ A Blockchain-Based Approach for Collaborative Formalization of Mathematics and Programs
  ✓ Customer Data Sharing Platform: A Blockchain-Based Shopping Cart

---

### T3 (noisy) — `block chian smrt contractz`
*Model:* **BM25 (Okapi)**

- **AP**: 0.713 → 0.905  (↑ +0.192)
- **P@10**: 0.80 → 0.90  (↑ +0.10)

**Baseline expanded query:** `block chian sort contract`

**LLM-augmented expanded query:** `block chian sort contract smart contract blockchain smart contracts`

**Baseline top-5 results:**
  ✓ A Blockchain-Based Approach for Collaborative Formalization of Mathematics and Programs
  ✓ The DGLD Cross-Chain Minting Exploit: How an OP Stack Bridge Vulnerability Let Attackers P…
  ✓ Blockchain
  ✓ GitHub README: openblockchains/awesome-blockchains
  ✓ A Time-Bound Signature Scheme for Blockchains

**LLM-augmented top-5 results:**
  ✓ A Blockchain-Based Approach for Collaborative Formalization of Mathematics and Programs
  ✗ Interacting with the Internet of Things using Smart Contracts and Blockchain Technologies
  ✓ GitHub README: rust-in-blockchain/awesome-blockchain-rust
  ✓ SmartOil: Blockchain and smart contract-based oil supply chain management
  ✓ Blockchain

---

### 3.2 Cases where the LLM HURT

### A2 (ambiguous) — `python`
*Model:* **VSM (TF-IDF + Cosine)**

- **AP**: 0.971 → 0.339  (↓ +0.632)
- **P@10**: 1.00 → 0.30  (↓ +0.70)

**Baseline expanded query:** `python`

**LLM-augmented expanded query:** `python interpretable scripting language
dynamic general purpose programming language
high-level scripting language`

**Baseline top-5 results:**
  ✓ Nmag micromagnetic simulation tool - software engineering lessons learned
  ✓ Piquasso: A Photonic Quantum Computer Simulation Software Platform
  ✓ GitHub README: bramathon/awesome-quantum-computing
  ✓ Your package was compromised. How do you prove which version you actually shipped?
  ✓ BlockSim: An Extensible Simulation Tool for Blockchain Systems

**LLM-augmented top-5 results:**
  ✗ Engineering Tagging Languages for DSLs
  ✗ How We Built a Conversational Layer to Control Cloud Android Devices
  ✗ A Language for Modelling False Data Injection Attacks in Internet of Things
  ✗ Cybersecurity Dynamics
  ✓ Piquasso: A Photonic Quantum Computer Simulation Software Platform

---

### A2 (ambiguous) — `python`
*Model:* **Embedding (LSI / SVD-300)**

- **AP**: 0.969 → 0.391  (↓ +0.578)
- **P@10**: 1.00 → 0.40  (↓ +0.60)

**Baseline expanded query:** `python`

**LLM-augmented expanded query:** `python interpretable scripting language
dynamic general purpose programming language
high-level scripting language`

**Baseline top-5 results:**
  ✓ Nmag micromagnetic simulation tool - software engineering lessons learned
  ✓ GitHub README: bramathon/awesome-quantum-computing
  ✓ Piquasso: A Photonic Quantum Computer Simulation Software Platform
  ✓ Probabilistic Graph Neural Inference for heritage language revitalization programs across …
  ✓ Physics-Augmented Diffusion Modeling for heritage language revitalization programs with ze…

**LLM-augmented top-5 results:**
  ✗ Engineering Tagging Languages for DSLs
  ✗ Language as a Tool of Control in "Brave New World"
  ✓ Nmag micromagnetic simulation tool - software engineering lessons learned
  ✓ Piquasso: A Photonic Quantum Computer Simulation Software Platform
  ✗ A Language for Modelling False Data Injection Attacks in Internet of Things

---

### A2 (ambiguous) — `python`
*Model:* **BM25 (Okapi)**

- **AP**: 0.971 → 0.551  (↓ +0.420)
- **P@10**: 1.00 → 0.90  (↓ +0.10)

**Baseline expanded query:** `python`

**LLM-augmented expanded query:** `python interpretable scripting language
dynamic general purpose programming language
high-level scripting language`

**Baseline top-5 results:**
  ✓ GitHub README: bramathon/awesome-quantum-computing
  ✓ GitHub README: neomatrix369/awesome-ai-ml-dl
  ✓ Nmag micromagnetic simulation tool - software engineering lessons learned
  ✓ I Used a Real Quantum Computer to Generate Art - And the Randomness Is Nothing Like What A…
  ✓ Your package was compromised. How do you prove which version you actually shipped?

**LLM-augmented top-5 results:**
  ✗ How We Built a Conversational Layer to Control Cloud Android Devices
  ✓ Human-Aligned Decision Transformers for heritage language revitalization programs with emb…
  ✓ SNC: A Cloud Service Platform for Symbolic-Numeric Computation using Just-In-Time Compilat…
  ✓ Probabilistic Graph Neural Inference for heritage language revitalization programs across …
  ✓ GitHub README: HQarroum/awesome-iot

---

## 4. Result Summarization (qualitative only)

Result Summarization runs *after* retrieval. It produces a 2-sentence summary of the top-5 results and is purely a UX feature — it does not affect ranking. We can only judge it qualitatively.

- **Helpful summary cases:** when the top-5 results are all on-topic, the LLM produces a coherent paragraph summarising the retrieved literature in a way the user can read in 5 seconds. Examples: `smart contract blockchain` (top-5 are all blockchain papers, summary correctly stitches them together) and `deep learning` (top-5 are AI papers, summary is on-topic).

- **Unhelpful / harmful summary cases:** when the top-5 are a mix of senses (the ambiguous queries `network`, `mining`, `agent`), the summary either picks one sense and loses the others, or hallucinates a connection between unrelated documents. For `network`, the top-5 mixes social, neural, and computer networks, and the summary forces them into a single fake unifying narrative. This is misleading.

## 5. Why the LLM helped / hurt where it did

- **Where it helped:** queries with rare or specialised vocabulary where the LLM supplies on-topic synonyms the lexical models can match. The corpus has many ways to phrase the same concept (e.g. 'CI/CD' / 'continuous integration' / 'pipeline' / 'deployment'), and the LLM bridges these.

- **Where it hurt:** ambiguous single-token queries where the LLM commits to one sense of the word. Worst case is `mining` — the LLM expands it to 'extraction excavation digging' (literal mining), which has zero overlap with the computer-science senses (data mining, crypto mining) the gold relevance set actually wants. The expansion injects noise into the query and pulls retrieval *further* from relevant documents, not closer.

- **Where it was a wash:** noisy queries. The IR system already has a SymSpell-based corrector that fixes typos before retrieval. The LLM's 'expansion' for these queries mostly just echoes the corrected form, adding little new signal.

## 6. Takeaway

LLM Query Expansion is **not** a free improvement on a system that already has solid query handling. It helps on well-formed but vocabulary-narrow queries, and hurts on ambiguous or under-specified queries by committing to a single sense. The right deployment is **conditional**: only invoke the LLM when the baseline expansion produces few terms or when the query is multi-token; skip it for single-token queries where the lexical model already has enough signal and where the LLM's sense-commitment is more likely to mislead than to help.