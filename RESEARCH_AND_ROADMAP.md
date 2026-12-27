# Research and roadmap

This document records industry findings used to design the current platform, then separates implemented capabilities from future work. Statistics below are taken from the cited sources. They are not estimates produced by this repository.

## Scope of the current system

Implemented now: motor-claim hybrid assessment on tabular claim files, configurable rules, relationship scoring, basic document indicators, explanations, investigation cases, and an authenticated API.

Not implemented: health-claim adjudication, life-claim beneficiary verification, OCR, deepfake classifiers, live bureau integrations, and multi-tenant insurer isolation.

## Global findings

### United States: staged accidents and organised motor fraud

**Technique.** Crash-for-cash and staged collisions, including swoop-and-squat and drive-down tactics, often combined with recruited passengers, medical providers, and lawyers.

**How it works.** Participants create or exploit a collision, then submit injury and vehicle claims. Commercial vehicles are targeted because of higher limits.

**Why existing detection can miss it.** A single-claim classifier may see a plausible low-speed collision. The pattern is often in repetition, timing, shared parties, and provider networks.

**How this system can help.** Rules flag late-night unwitnessed incidents, missing police reports, and claims soon after inception. Graph scoring looks for repeated locations, vehicles, and ZIPs. These are investigation indicators only.

**Sources.**

- NICB, 16 November 2026: AI mentions in questionable claims rose more than 1,400% from 2025 to mid-2026; NICB identified more than 1,600 organised crime rings in 2025. https://nicb.org/news/news-releases/new-nicb-intelligence-details-top-emerging-fraud-trends-2026-and-beyond
- NICB 2025 Annual Report: 208,956 questionable claim submissions reviewed; 1,647 new organised crime rings identified. https://nicb.com/annual-reports/2025-annual-report
- NAIC Antifraud Task Force minutes, 24 March 2026, citing NICB: questionable claims submitted in 2025 rose over 16%; suspected staged accidents rose nearly 35%; suspected fake or exaggerated injuries rose 43%. https://content.naic.org/sites/default/files/national_meeting/17_Minutes-AFTF_1.pdf
- Coalition Against Insurance Fraud, 22 August 2025: NICB reported a 23% increase in staged auto accidents from 2023 to 2024 and a 38% jump for staged accidents involving commercial vehicles. https://insurancefraud.org/publications/fraud-news-weekly-august-22-2025/
- FBI case example: late-night unwitnessed staged crashes and repeated participants. https://www.fbi.gov/news/stories/staged-accident-ring (1 November 2017)
- NICB summary of Operation Sideswipe indictments, 9 December 2024. https://www.nicb.org/news/regional-news/two-new-orleans-law-firms-charged-staging-accidents-settlements

### United Kingdom: exaggerated loss, contrived incidents, and identity-enabled motor fraud

**Technique.** Exaggerated repair or loss values, staged or contrived incidents, ghost broking, and stolen identities used to obtain cover or support claims.

**How it works.** Claimants inflate quantum, fabricate circumstances, or use false identities and documents. Application fraud can precede a later claim.

**Why existing detection can miss it.** Quantum inflation can look like a genuine repair dispute. Identity and document issues often sit outside a tabular claim model.

**How this system can help.** Rules compare severity with vehicle claim amount and check claim-component arithmetic. Document hashing can catch reused evidence files. Identity and ghost-broking controls remain future work because the sample file has no application or identity documents.

**Sources.**

- ABI, 6 October 2026: UK insurers detected £1.34 billion of fraudulent claims in 2025 across 93,900 cases; motor accounted for 51,900 claims worth £625 million; exaggerated loss was the most common type with 26,900 cases; contrived incident and loss fraud rose 30% to around 5,600 cases. https://www.abi.org.uk/media-hub/news-post/fraudsters-target-bigger-payouts-as-insurers-detect-134-billion-of-bogus-claims
- IFB, 13 May 2025: ghost broking grew by over 50% in two years; around 115,000 fraudulent motor policies detected in 2023-24. https://www.insurancefraudbureau.org/media-centre/ifb-news/2025/don-t-get-it-ghosted-new-drivers-warned-of-rise-in-fake-car-insurance-deals-on-social-media
- IFB, 30 September 2025: stolen identities used in insurance scams more than seven times higher than in 2021. https://insurancefraudbureau.org/media-centre/ifb-news/2025/the-uk-s-top-policy-fraud-hotspots-revealed-as-public-warned-of-rise-in-identity-theft

### Europe: cross-border fraud and AI-manipulated evidence

**Technique.** Cross-border claims fraud and AI-altered photographs or documents.

**How it works.** Fraudsters exploit national silos and submit manipulated digital evidence. Dutch insurers reported a case in which a claimed carpet stain existed only in an AI-edited photo.

**Why existing detection can miss it.** Tabular models do not inspect pixels or document provenance. A missing EXIF tag is also common after messaging-app compression, so metadata is weak evidence.

**How this system can help.** Document intelligence currently checks duplicates, file constraints, and metadata, and labels those findings as indicators. It does not classify an image as AI-generated.

**Sources.**

- Insurance Europe annual report fraud chapter, 2023-2024: detected and undetected fraud estimated at approximately 10% of total claims expenditure in Europe. https://www.insuranceeurope.eu/downloads/ar-2024-fraud/Fraud.pdf
- Dutch Association of Insurers / CBV, 12 November 2026: 9,979 detected frauds in 2025; AI used to falsify damage photos; a signal is not proof of fraud. https://www.verzekeraars.nl/en/publications/news/nearly-10-000-insurance-frauds-detected-ai-appears-in-false-claims

### Health and medical fraud

**Technique.** Phantom billing, unnecessary treatment, provider collusion, and identity misuse.

**How it works.** Providers bill for services not rendered or not needed, sometimes using stolen identities at industrial scale.

**Why existing detection can miss it.** Motor-claim features do not describe procedure codes, provider networks, or beneficiary complaints.

**How this system can help.** Not with the current dataset. The architecture can later add provider graphs and billing rules if medical claims data are supplied.

**Sources.**

- NHCAA: healthcare fraud losses estimated in the tens of billions annually; conservative estimate 3% of expenditures. https://www.nhcaa.org/tools-insights/about-health-care-fraud/the-challenge-of-health-care-fraud/
- NHCAA top schemes of 2025: skin substitutes, phantom providers, and home health. https://www.nhcaa.org/events/topschemesof2025/
- US Department of Justice, 30 June 2025: 2025 National Health Care Fraud Takedown charged 324 defendants in schemes involving over $14.6 billion alleged intended loss; Operation Gold Rush alleged $10.6 billion in false catheter and DME claims using stolen identities of over one million Americans. https://www.justice.gov/opa/pr/national-health-care-fraud-takedown-results-324-defendants-charged-connection-over-146

### Life insurance fraud

**Technique.** Misrepresentation, false beneficiary changes, impersonation, and deceased-estate fraud.

**How it works.** Insiders or outsiders alter beneficiary details, fabricate death documents, or impersonate parties to collect benefits.

**Why existing detection can miss it.** Life claims need policy servicing history, identity checks, and document authenticity review.

**How this system can help.** Not with the current motor sample. Future life modules would need beneficiary, document, and payment-account data.

**Sources.**

- ASISA, 11 November 2026: South African life insurers detected 13,897 fraud and dishonesty cases in 2025 and prevented R1.6 billion; fraudulent life claims fell to 3,854 cases but actual losses rose to R54.9 million. https://www.asisa.org.za/media-releases/intensified-fraud-prevention-efforts-by-life-insurers-and-investment-companies/
- Monetary Authority of Singapore, 23 October 2025: prohibition orders after a claims assessor made false claims of about S$1.9 million by adding beneficiary accounts and approving fictitious claims. https://www.mas.gov.sg/regulation/enforcement/enforcement-actions/2025/mas-issues-prohibition-orders-against-two-individuals-convicted-for-insurance-fraud
- Hong Kong Insurance Authority, 21 March 2024: ban after a false signature was witnessed and a beneficiary form was fabricated. https://www.ia.org.hk/en/infocenter/press_releases/20240321.html

### Emerging digital fraud

**Technique.** Generative AI documents, manipulated photos, synthetic identities, and coordinated networks.

**How it works.** Readily available tools can fabricate records, accident photos, and identities. Coalition member reporting in 2026 also described organised collision claims with modest first estimates, later supplements, weak photo sets, and suspected manipulated images.

**Why existing detection can miss it.** Hash matching finds exact reuse, not a newly generated fake. Deepfake detection needs specialised models and human examination.

**How this system can help.** Duplicate hashes, metadata tags, and consistency rules provide first-line indicators. Confirmed authenticity analysis is future work.

**Sources.**

- NICB, 16 November 2026, cited above.
- IAIS Application Paper on the supervision of artificial intelligence, July 2025: GenAI can produce fake reports or images such as a car with false damage; fraud systems need explainability and human oversight. https://www.iais.org/uploads/2025/07/Application-Paper-on-the-supervision-of-artificial-intelligence.pdf
- Coalition Against Insurance Fraud member alert, 3 June 2026: transnational organised collision scheme indicators, including suspected manipulated or AI-generated images. https://insurancefraud.org/wp-content/uploads/6.3.2026-Coalition-Member-Alert_-Transnational-Organized-Collision-Fraud-Scheme.pdf
- Coalition / PwC generative AI study briefing, 23 September 2025: claim phase was the most frequently cited stage for GenAI misuse among surveyed organisations. https://icae.com/wp-content/uploads/2025/09/Brent-Walker-ICAE-9_23_2025-Coalition-Against-Insurance-Fraud.pdf

## Privacy and automated decisions

UK GDPR restricts solely automated decisions with legal or similarly significant effects. Individuals must be able to obtain human intervention and challenge such decisions. Fraud detection may also limit how much detection logic is disclosed to the claimant, but investigators still need an explanation.

Source: ICO guidance on automated decision-making and profiling. https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/individual-rights/individual-rights/rights-related-to-automated-decision-making-including-profiling

This is why the platform opens cases for human review and states that a score is not proof of fraud.

## Dataset assessment

The bundled `insurance_data.csv` matches the public 1,000-row auto-claims file circulated as Mendeley dataset `992mh7dk9y` / Kaggle `insurance_claims`, with a 24.7% `fraud_reported=Y` rate.

Sources:

- https://data.mendeley.com/datasets/992mh7dk9y/2
- https://www.kaggle.com/datasets/mexwell/insurance-claims

A public forensic review argues that some categorical fields and the fraud signal may be synthetic or borrowed from unrelated census data. That review is not treated as proof of origin, but it is a reason not to generalise sample metrics to real insurer books.

Source: https://www.predictifyanalytics.com/projects/fraud-dataset-forensics

The sample has unique incident locations, so location-based ring detection cannot be demonstrated on this file. Vehicle identity and ZIP repeats can still be scored.

## Research-driven design decisions

| Finding | Design response | Status |
| --- | --- | --- |
| Staged accidents often involve timing, witnesses, and repetition | Late-night/no-witness rule, inception-timing rule, graph links | Implemented |
| Exaggerated motor loss is common | Severity vs vehicle-claim rule and amount-consistency rule | Implemented |
| Organised rings reuse parties and assets | NetworkX graph over available identifiers | Implemented, limited by sample fields |
| AI-edited evidence is emerging | Hash, type, size, and metadata indicators | Implemented as indicators only |
| Single models are insufficient | Hybrid scoring with separate probability and operational risk | Implemented |
| Automated denial is legally and operationally unsafe | Explanations, disclaimer, case queue | Implemented |
| Health, life, OCR, deepfakes need different data | Documented as future modules | Not implemented |

## Implemented improvements resulting from research

- Configurable motor red flags rather than a black-box label
- Relationship scoring for repeated claim attributes
- Evidence reuse checks
- Investigator workflow and audit trail
- Explicit separation of fraud probability from operational risk
- Human-review requirement for medium and high risk claims

## Future opportunities and prioritised roadmap

1. **Insurer-specific retraining and calibration.** Accept a carrier's labeled book, monitor drift, and set review capacity from investigator staffing.
2. **Richer identity graph.** Add phone, email, bank account, repairer, medical provider, and device identifiers where lawfully available.
3. **Document OCR and consistency.** Extract estimate amounts and dates, then compare them with the claim record.
4. **Image forensics.** Add perceptual hashing and a separately validated manipulation detector. Keep outputs as indicators.
5. **Health and life modules.** Only after suitable labeled data and legal review.
6. **Integration adapters.** Claims, policy, CRM, and document systems, tested with real credentials.
7. **Enterprise controls.** SSO, tenant isolation, encryption at rest, retention jobs, and DPIA templates.
8. **Stronger explainability.** Add SHAP for the supervised component once the dependency is approved.

Each future item should be accepted only if it addresses a documented fraud pattern, can be tested, and improves investigator decisions.
