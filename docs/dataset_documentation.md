# Dataset documentation

Input: `apg_arabic_seven_patterns_clean.csv` (restricted research material).

The supplied input was checked: 322 rows, 46 source IDs, 245 legitimate and 77 phishing. Seven language conditions each have 46 rows: ORIGINAL, EN_ONLY, AR_EN, AR_WITH_EN_TERM, SAUDI_DIALECT, SAUDI_AR_EN, SAUDI_AR_WITH_EN_TERM. Labels are 0 = legitimate; 1 = phishing. Variants of the same source are not independent observations. Source labels are provisional, not independently adjudicated.

Dataset sources: APG Arabic Phishing Guard (https://github.com/hashme-husban/APG-Arabic-Phishing-Guard) and team-supplied Arabic_Spam_test.csv (original publication details pending). Generic unverified spam was not automatically labeled phishing. License and permission verification remains outstanding for both sources and derived texts. No license is asserted by this package.

Known bias: all 77 positive variants originate from APG and contain URLs; 49 legitimate variants contain URLs. Source and URL bias may contribute to failure on unfamiliar scenarios. The structured URL, EMAIL and PHONE fields are not used as model inputs. The text field can still contain these tokens.

The private input, learned model, raw predictions and error text must not be publicly redistributed without authorization. The included 14 synthetic controls are separate from training and contain no active phishing URLs or real contact details. They are scenario checks, not a real-world benchmark.

The dataset supports multilingual SMS classification.
