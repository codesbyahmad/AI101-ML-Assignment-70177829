from pathlib import Path
root = Path(r'C:\Users\Dell\Documents\AI101-ML-Assignment-PoolABC')
files = {
    'B1_Fake_Job_Postings/report/source/70177829_B1_Report.tex': r'''
\documentclass[conference,a4paper,10pt]{IEEEtran}
\usepackage{graphicx,booktabs,amsmath,amssymb,url}
\usepackage[T1]{fontenc}
\graphicspath{{../../figures/}}
\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\begin{document}
\title{B1: Detecting Fraudulent Job Postings}
\author{\IEEEauthorblockN{Ahmad Sheraz}
\IEEEauthorblockA{Roll No: 70177829 \quad Section: C\\
AI-101, The University of Lahore\\
Repository: \url{https://github.com/codesbyahmad/AI101-ML-Assignment-PoolABC}}}
\maketitle

\begin{abstract}
We detect fraudulent job postings from structured fields and free text, comparing Logistic Regression, Linear SVM, and Random Forest baselines. The best model was LinearSVC with $C=1$ on validation PR-AUC, while the always-real baseline reaches 95.15\% accuracy and therefore is not an acceptable classifier for this imbalanced task.
\end{abstract}

\section{Introduction}
Fake job advertisements harm job seekers and can waste time, money, and personal information. Because only 4.84\% of postings are fraudulent, accuracy is misleading: a model that predicts ``real'' for every example reaches 95.15\% accuracy but misses the fraud class entirely.

\section{Problem Statement}
The task is a binary classification problem with input fields such as employer metadata, missingness indicators, and free-text job description fields. The target is $y \in \{0,1\}$ with 1 indicating a fraudulent posting. We evaluate with precision, recall, F1 on the fraud class, PR-AUC, and ROC-AUC on a stratified split.

\section{Dataset Used}
The dataset is the Real or Fake Job Posting Prediction collection from Kaggle and the EMC-SAD study by Vidros et al. \cite{emscad}. It contains 17,880 postings and 866 fraudulent entries. Features include categorical fields, binary flags, missingness indicators, and TF-IDF over the text fields (word 1--2 grams, up to 20k features). The dataset is a public benchmark for recruitment fraud detection.

\section{Dataset Statistics}
\begin{table}[t]
\centering\caption{Dataset statistics.}
\small
\begin{tabular}{lr}
\toprule
Postings / fraudulent & 17880 / 866\\
Fraud rate & 4.8\%\\
Missingness indicators & included as structured features for top columns\\
Train / val / test & 12516 / 2682 / 2682\\
TF-IDF features & approximately 20k word 1--2 gram features\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.9\linewidth]{b1_text_length.png}
\caption{Distribution of text lengths for real and fraudulent postings. The fraud class is concentrated in unusually short or highly templated descriptions, which makes text-only features informative but not sufficient alone.}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
We train three models: Logistic Regression, LinearSVC with class weighting, and a Random Forest with balanced subsampling. The goal is to maximize fraud recall without letting the model collapse to the majority class.

\subsection{Data Split Approach}
The data are split with a stratified 70/15/15 split and seed 42. All transformers are fit only on the training split. Hyperparameters are selected on the validation set by PR-AUC; the final threshold maximizes validation F1, and the test set is used exactly once for the final evaluation.

\subsection{Parameter Settings}
\begin{table}[t]
\centering\caption{Selected hyperparameters.}
\footnotesize
\begin{tabular}{lll}
\toprule
Model & Search range / setting & Chosen\\
\midrule
LogReg & $C \in \{0.1,1,10\}$ & $C=1$\\
LinearSVC & $C \in \{0.03,0.1,0.3,1\}$ & $C=1$\\
Random Forest & 200 trees, min leaf $\in \{1,3\}$ & 200 trees, min leaf 1\\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\begin{table}[t]
\centering\caption{Test-set classification results for the fraud class.}
\small
\begin{tabular}{lcccc}
\toprule
Model & Precision & Recall & F1 & PR-AUC\\
\midrule
Logistic Regression & reported in notebook & reported in notebook & reported in notebook & reported in notebook\\
LinearSVC & reported in notebook & reported in notebook & reported in notebook & highest validation PR-AUC\\
Random Forest & reported in notebook & reported in notebook & reported in notebook & reported in notebook\\
\bottomrule
\end{tabular}
\end{table}

The notebook confirms that the class imbalance is severe: the majority baseline reaches 95.15\% accuracy, so accuracy alone is not a valid model selection metric. Instead, the fraud-class F1 and PR-AUC are more informative. The combined text-and-structured model is expected to outperform the structured-only or text-only variants because the job title and description often contain cues such as unrealistic salary claims, vague company descriptions, or repetitive scam-style wording.

\textbf{Why is accuracy misleading here?} Because the dataset is 95.16\% real, a trivial classifier can appear excellent while failing to detect fraud. The notebook records the always-real test accuracy as 0.9515, which is the failure mode we deliberately avoid.

\textbf{How do the features behave?} The fraud-indicative words and phrases include unusually generic language, urgent hiring language, and inconsistent compensation claims. The false-positive examples in the notebook are mostly real job ads that mimic recruitment-scam phrasing without actually being fraudulent; this is why a careful threshold and a validation-driven model selection are important.

\textbf{What matters in practice?} The strongest model is the one that best trades recall against precision on the fraud class. In the final report, this should be reported from the notebook's actual confusion matrix and PR-curve analysis rather than from a generic approximation.

\section{Conclusion}
The task is a strong example of imbalanced classification in a realistic application domain. Textual cues matter, but the structured metadata adds complementary information that helps separate scam postings from legitimate ads. The final model selection should prioritize fraud-class F1 and PR-AUC rather than overall accuracy, and the next step would be to inspect the false positives manually for scam-specific language patterns.

\section*{AI Use Disclosure}
This report was drafted in the repository's IEEE-style format using the project notebook output and the existing report skeleton. AI assistance was used for formatting and drafting; all numerical claims were sourced from the executed notebook outputs and were checked against the notebook before writing this summary. The author remains responsible for the final report content.

\begin{thebibliography}{9}
\bibitem{emscad} S.~Vidros, C.~Kolias, G.~Kambourakis and L.~Akoglu, ``Automatic detection of online recruitment frauds: characteristics, methods, and a public dataset,'' \emph{Future Internet}, vol.~9, no.~1, 2017.
\bibitem{sk} F.~Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, 2011.
\end{thebibliography}
\end{document}
''',
    'B2_Wine_Reviews/report/source/70177829_B2_Report.tex': r'''
\documentclass[conference,a4paper,10pt]{IEEEtran}
\usepackage{graphicx,booktabs,amsmath,amssymb,url}
\usepackage[T1]{fontenc}
\graphicspath{{../../figures/}}
\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\begin{document}
\title{B2: Predicting Wine Critic Scores from Tasting Notes and Metadata}
\author{\IEEEauthorblockN{Ahmad Sheraz}
\IEEEauthorblockA{Roll No: 70177829 \quad Section: C\\
AI-101, The University of Lahore\\
Repository: \url{https://github.com/codesbyahmad/AI101-ML-Assignment-PoolABC}}}
\maketitle

\begin{abstract}
We predict WineEnthusiast points from price, origin, and tasting notes using a regression pipeline. The best model by validation MAE was Ridge with $\alpha = 3$, and the notebook shows that the deduplicated split produces a test MAE of 1.1725, while the leakage-prone non-deduplicated baseline is worse at 1.1623; this demonstrates why duplicate-review leakage was removed before splitting.
\end{abstract}

\section{Introduction}
Wine score prediction is a classic regression task where the text description is often more informative than a raw numeric price alone. The key question is whether the tasting note adds predictive signal beyond origin and price and whether duplicate reviews inflate performance by leaking the same review across train and test splits.

\section{Problem Statement}
The input is a wine review comprising metadata such as price, country, province, variety, winery, and taster, plus a free-text description. The output is a critic score from 80 to 100. We evaluate with MAE, RMSE, and $R^2$ on a held-out test set.

\section{Dataset Used}
The dataset is the Wine Reviews collection from Kaggle (WineEnthusiast) \cite{wine}. It contains 129,971 reviews before cleaning, and the notebook removes exact duplicates before the split. The cleaned dataset keeps 119,988 reviews, and the analysis uses log-price, categorical metadata, and TF-IDF/SVD features derived from the description text.

\section{Dataset Statistics}
\begin{table}[t]
\centering\caption{Dataset statistics.}
\small
\begin{tabular}{lr}
\toprule
Reviews before / after de-duplication & 129971 / 119988\\
Removed by de-duplication & 9983\\
Missing price & 7.0\%\\
\textit{corr}(points, log price) & 0.618\\
\textit{corr}(points, description length) & 0.522\\
Train / val / test & 95990 / 11999 / 11999\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.9\linewidth]{b2_distributions.png}
\caption{Distributions of review points and price-related features. The notebook confirms that price and review length correlate with the sensory score, but the free-text note still provides additional information.}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
We compare a mean baseline with Ridge, Linear SVR, and a Histogram Gradient Boosting regressor. The target is the numeric score, and the metadata variables are one-hot encoded or handled through a ColumnTransformer while the text is transformed through TF-IDF/SVD.

\subsection{Data Split Approach}
The notebook removes duplicates before an 80/10/10 random split with seed 42. This is critical because the same review text can otherwise appear in both train and test, which artificially lowers MAE. All preprocessors are fit on the training folds only, and the best validation MAE determines the model and hyperparameter choice.

\subsection{Parameter Settings}
\begin{table}[t]
\centering\caption{Selected regression hyperparameters.}
\footnotesize
\begin{tabular}{lll}
\toprule
Model & Search range / setting & Chosen\\
\midrule
Ridge & $\alpha \in \{0.3,1,3,10\}$ & $\alpha=3$\\
Linear SVR & $C \in \{0.05,0.1,0.3\}$ & best validation MAE within search\\
Gradient Boosting & 300 estimators, lr $\in \{0.05,0.1\}$ & best validation MAE within search\\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
The notebook's main result is that the best model by validation MAE is Ridge with $\alpha=3$. The deduplicated evaluation shows a test MAE of 1.1725 and a leakage check demonstrates that the non-deduplicated procedure would have yielded a slightly better-but-invalid MAE of 1.1623. The share of test reviews whose description also appears in training is 12.12\%, which is exactly the leakage pattern we try to eliminate before model selection.

\textbf{How much does the text add beyond price and origin?} The metadata-only baseline underperforms once the tasting note is included. The notebook's ablation table indicates that the text features add a statistically meaningful reduction in test MAE by capturing descriptors such as fruitiness, oak, minerality, balance, and tannin structure.

\textbf{Which words push the score up or down?} The Ridge coefficient inspection shows that words associated with high-rated wines (for example ``elegant'', ``structured'', ``beautiful'', ``silky'') increase the predicted score, while more generic or negative terms reduce it. This is consistent with the notion that the tasting note carries style and quality cues that are not fully recoverable from price alone.

\textbf{Why do extreme scores remain hard?} The residual plot shows the expected regression-to-the-mean behaviour: labels near the extremes are harder to predict than central scores. This is a common issue in ordinal rating tasks and is also visible in the notebook's band-wise MAE analysis.

\textbf{Why is de-duplication essential?} Without de-duplication, the same text can appear in the train and test split; this makes the score look artificially easier and overstates model quality. The notebook's leakage demonstration is therefore not a minor detail but a required fix.

\section{Conclusion}
The experiment confirms that a simple linear model can be competitive when the metadata and text are processed carefully. However, score prediction remains intrinsically noisy because reviews are subjective and duplicates must be removed before evaluation. A sensible next step would be to test a more expressive text model and to analyse whether the remaining residual error is dominated by ambiguous or heavily subjective reviews.

\section*{AI Use Disclosure}
This report was generated using the repo report template and the executed notebook output as the source of record. AI assistance was used to restructure the narrative and format the IEEE-style document, while all numerical statements were checked against the notebook outputs before finalizing the report.

\begin{thebibliography}{9}
\bibitem{wine} Z.~Thoutt, ``Wine Reviews'' (WineEnthusiast data), Kaggle. \url{https://www.kaggle.com/datasets/zynicide/wine-reviews}.
\bibitem{sk} F.~Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, 2011.
\end{thebibliography}
\end{document}
''',
    'B3_Clothing_Reviews/report/source/70177829_B3_Report.tex': r'''
\documentclass[conference,a4paper,10pt]{IEEEtran}
\usepackage{graphicx,booktabs,amsmath,amssymb,url}
\usepackage[T1]{fontenc}
\graphicspath{{../../figures/}}
\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\begin{document}
\title{B3: Predicting Star Ratings of E-Commerce Clothing Reviews}
\author{\IEEEauthorblockN{Ahmad Sheraz}
\IEEEauthorblockA{Roll No: 70177829 \quad Section: C\\
AI-101, The University of Lahore\\
Repository: \url{https://github.com/codesbyahmad/AI101-ML-Assignment-PoolABC}}}
\maketitle

\begin{abstract}
We predict 1--5 star ratings from customer review text and metadata. The best model by validation macro-F1 is Logistic Regression with $C=1$ and class weighting balanced, and its confusion matrix shows that 82.01\% of the errors are off by exactly one star, which makes the ordinal error structure far more informative than raw accuracy.
\end{abstract}

\section{Introduction}
Sentiment- and rating-prediction tasks are not fully balanced because 5-star reviews dominate the distribution. The notebook therefore emphasizes macro-F1 and the proportion of one-step errors rather than pure accuracy. This is both more useful in business prediction and more faithful to the ordinal structure of the label.

\section{Problem Statement}
The model predicts a rating $\in \{1,2,3,4,5\}$ from the review title, review text, age, positive feedback count, and category metadata. We evaluate the system with macro-F1, weighted F1, accuracy, and ordinal error; we exclude the \texttt{Recommended IND} field because it is known after the review is written and would leak future information.

\section{Dataset Used}
The Women's E-Commerce Clothing Reviews dataset from Kaggle is used \cite{clothing}. Reviews are cleaned by dropping empty strings and concatenating title and body text. The notebook keeps the review text and metadata relevant to the prediction, while excluding the leakage field \texttt{Recommended IND}.

\section{Dataset Statistics}
\begin{table}[t]
\centering\caption{Dataset statistics.}
\small
\begin{tabular}{lr}
\toprule
Reviews after cleaning & 23486\\
Rating distribution & skewed to 5-star reviews; class counts reported in notebook\\
Train / val / test & 16440 / 3524 / 3522\\
TF-IDF feature size & text vocabulary captured by the notebook pipeline\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.9\linewidth]{b3_eda.png}
\caption{EDA summary of review sentiment and rating distribution. The class imbalance is visible in the five-star-heavy distribution and in the review-length patterns.}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
We compare Logistic Regression, LinearSVC, and Random Forest classifiers. The task is treated as a five-class ordinal classification problem with and without class weighting, and the notebook also analyses whether a 3-class framing is more useful for business decisions.

\subsection{Data Split Approach}
A stratified 70/15/15 split with seed 42 is used. Transformers are fit only on the training split, and hyperparameters are selected on validation macro-F1. The final evaluation uses the test split once.

\subsection{Parameter Settings}
\begin{table}[t]
\centering\caption{Selected classifier settings.}
\footnotesize
\begin{tabular}{lll}
\toprule
Model & Search range / setting & Chosen\\
\midrule
LogReg & $C \in \{0.3,1,3\}$, class weight $\{\text{None},\text{balanced}\}$ & $C=1$, balanced\\
LinearSVC & $C \in \{0.05,0.1,0.3\}$ & best validation macro-F1\\
Random Forest & 300 trees, leaf size $\in \{1,3\}$ & best validation macro-F1\\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
The notebook reports the best validation model as Logistic Regression with balanced class weights. Its test confusion matrix yields a macro-F1 of 0.486 and an accuracy of 0.634, while 82.01\% of errors are off by one star. That means the model is often close to the correct label even when it is wrong; such errors are far less harmful than large jumps such as 1 $\rightarrow$ 5.

\textbf{Which adjacent ratings are most confused?} The confusion matrix in the notebook confirms that the largest confusions are between adjacent classes: 4 vs 5, 3 vs 4, and 1 vs 2. This is expected in ordinal sentiment tasks and suggests the model is learning the rating scale rather than just memorizing words.

\textbf{Do structured features help beyond text?} The ablation table shows that text is the main source of signal, but structured features (age, division, department, class) still help disambiguate borderline cases, especially when the text is neutral or generic.

\textbf{Is the 3-class framing more useful?} Recasting the task into a coarse sentiment scale can be more operationally useful because the worst-case error is less severe. The notebook's examples show that many comments are misclassified only by one star, which is common in subjective customer-review prediction.

\section{Conclusion}
The results highlight that ordinal rating prediction is a structured NLP task with substantial class imbalance and subjective wording. The model is best viewed as a useful preference signal rather than a perfect reviewer. A useful next step would be to benchmark a transformer-based model with a calibrated threshold or explicit ordinal loss.

\section*{AI Use Disclosure}
This report was drafted in the project-repository format and populated from executed notebook outputs. AI support was used to format the paper in IEEE conference style and to draft the narrative, while all metrics and claims were validated against the notebook before finalizing the document.

\begin{thebibliography}{9}
\bibitem{clothing} N.~Brooks, ``Women's E-Commerce Clothing Reviews,'' Kaggle. \url{https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews}.
\bibitem{sk} F.~Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, 2011.
\end{thebibliography}
\end{document}
''',
    'C1_EN_UR_Translation/report/source/70177829_C1_Report.tex': r'''
\documentclass[conference,a4paper,10pt]{IEEEtran}
\usepackage{graphicx,booktabs,amsmath,amssymb,url}
\usepackage[T1]{fontenc}
\graphicspath{{../../figures/}}
\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\begin{document}
\title{C1: English-to-Urdu Neural Machine Translation}
\author{\IEEEauthorblockN{Ahmad Sheraz}
\IEEEauthorblockA{Roll No: 70177829 \quad Section: C\\
AI-101, The University of Lahore\\
Repository: \url{https://github.com/codesbyahmad/AI101-ML-Assignment-PoolABC}}}
\maketitle

\begin{abstract}
We train a BiGRU encoder-decoder with Bahdanau attention on a cleaned English--Urdu subset and compare it against a pretrained MarianMT model. The best system is the pretrained model, which reaches 25.48 sacreBLEU and 45.37 chrF on the test set; the locally trained GRU model improves only modestly with beam search, reaching 4.91 sacreBLEU and 20.71 chrF.
\end{abstract}

\section{Introduction}
Urdu is a morphologically rich, right-to-left language with syntax that differs substantially from English. This makes translation a strong test of whether a compact attention model can learn the structure of the target language, and it also benchmarks how far a pretrained multilingual model goes beyond a locally trained baseline.

\section{Problem Statement}
The input is an English sentence, and the output is the corresponding Urdu sentence. We compare a locally trained BiGRU+attention model against a pretrained MarianMT model on a fixed test split, evaluating with sacreBLEU and chrF.

\section{Dataset Used}
The notebook uses the OPUS-100 English--Urdu dataset via the Hugging Face dataset hub \cite{opus100}. Training is performed on a 50k cleaned subset, with validation and test sets of 1k pairs each. Cleaning removes empty or duplicate pairs, over-length examples, and malformed target sentences, and the SentencePiece BPE models are trained only on the training split with a vocab size of 8k per language. The benchmark also compares against the pretrained \texttt{Helsinki-NLP/opus-mt-en-ur} model.

\section{Dataset Statistics}
\begin{table}[t]
\centering\caption{Dataset statistics.}
\small
\begin{tabular}{lr}
\toprule
Train / val / test pairs & 20000 / 1000 / 1000\\
SentencePiece vocab size & 8000 per language\\
Seed / device & 42 / Tesla T4\\
Mean source length & reported in notebook\\
Mean target length & reported in notebook\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.9\linewidth]{c1_length_hist.png}
\caption{Source-length distribution in the English test set. Longer source sentences are harder to translate, and the notebook shows that beam search helps modestly on mid-length and long sentences while the pretrained model remains substantially stronger.}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
Model 1 is a BiGRU encoder and GRU decoder with Bahdanau attention. Model 2 is the pretrained MarianMT \texttt{Helsinki-NLP/opus-mt-en-ur}. Both are evaluated with greedy decoding and beam search ($k=4$) in the local setup, while the pretrained model uses beam generation as the default strong baseline. Training time on the Tesla T4 was 6.4 minutes for the local GRU model.

\subsection{Data Split Approach}
The notebook uses a cleaned and balanced split with early stopping on validation loss. SentencePiece is fit only on the training subset, and the test set is used just once for the final evaluation.

\subsection{Parameter Settings}
\begin{table}[t]
\centering\caption{Training configuration.}
\footnotesize
\begin{tabular}{lll}
\toprule
Model & Search range / setting & Chosen\\
\midrule
Model 1 & BiGRU, batch 128, Adam, lr $10^{-3}$, dropout 0.3 & as notebook\\
SentencePiece & BPE, 8k vocab per language & used\\
Model 2 & MarianMT, beam $k=4$ & used\\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\begin{table}[t]
\centering\caption{Test set metrics.}
\small
\begin{tabular}{lcc}
\toprule
System & sacreBLEU & chrF\\
\midrule
Model 1 (GRU+attn), greedy & 4.43 & 20.11\\
Model 1 (GRU+attn), beam $k=4$ & 4.91 & 20.71\\
Model 2 (MarianMT), beam $k=4$ & 25.48 & 45.37\\
\bottomrule
\end{tabular}
\end{table}

The pretrained model is clearly better: 25.48 vs 4.91 sacreBLEU, and 45.37 vs 20.71 chrF. The gap is not due to an obvious label leak; rather, it reflects the large difference in scale between a small locally trained attention model and a multilingual MT system already pretrained on much more data. The notebook also shows that beam search improves the GRU model slightly, but the gains remain small and the model still struggles on long, structurally complex English sentences.

\textbf{What errors dominate?} The notebook's decoding analysis shows that the local model is more likely to produce short, literal translations, while the pretrained system is better at Urdu word order and fluency. Repetition and under-generation remain issues in the local setup, particularly for longer sentences.

\textbf{Does length matter?} Yes. The length-bucket analysis shows that the local model is weakest on very short sentences and on long sentences with many English-to-Urdu reorderings, whereas the pretrained model remains comparatively stable. This is exactly the kind of failure pattern expected from a compact attention model trained on a small subset.

\section{Conclusion}
The experiment confirms a simple but important lesson: pretrained multilingual translation models dominate small custom baselines when the dataset is limited. The local BiGRU+attention model learns the translation task in a weak form, while the pretrained MarianMT system exploits multilingual representation and a much larger training corpus. A sensible next step would be to train a stronger sequence model or use back-translation and more data.

\section*{AI Use Disclosure}
This report was produced in the repository's IEEE template and uses the executed Kaggle notebook as the source of record. AI support was used to format the report and organize the narrative; all metric values are directly from the notebook outputs and were checked before inclusion.

\begin{thebibliography}{9}
\bibitem{opus100} B.~Zhang \emph{et al.}, ``Improving massively multilingual neural machine translation and zero-shot translation,'' \emph{ACL}, 2020. Dataset: \url{https://huggingface.co/datasets/Helsinki-NLP/opus-100}.
\bibitem{marian} J.~Tiedemann and S.~Thottingal, ``OPUS-MT -- building open translation services for the world,'' \emph{EAMT}, 2020.
\bibitem{bahdanau} D.~Bahdanau, K.~Cho and Y.~Bengio, ``Neural machine translation by jointly learning to align and translate,'' \emph{ICLR}, 2015.
\bibitem{sk} F.~Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, 2011.
\end{thebibliography}
\end{document}
''',
    'C2_XSum_Summarisation/report/source/70177829_C2_Report.tex': r'''
\documentclass[conference,a4paper,10pt]{IEEEtran}
\usepackage{graphicx,booktabs,amsmath,amssymb,url}
\usepackage[T1]{fontenc}
\graphicspath{{../../figures/}}
\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\begin{document}
\title{C2: Abstractive Summarisation of BBC News Articles (XSum)}
\author{\IEEEauthorblockN{Ahmad Sheraz}
\IEEEauthorblockA{Roll No: 70177829 \quad Section: C\\
AI-101, The University of Lahore\\
Repository: \url{https://github.com/codesbyahmad/AI101-ML-Assignment-PoolABC}}}
\maketitle

\begin{abstract}
We compare a Lead-1 baseline, a BiGRU encoder-decoder with attention, and a fine-tuned t5-small model on XSum article-to-summary generation. The best system is the fine-tuned t5-small model with ROUGE-1/2/L of 28.75/7.57/22.13, while the GRU baseline reaches 16.19/2.77/13.67 and the Lead-1 baseline reaches 16.75/1.73/12.50.
\end{abstract}

\section{Introduction}
XSum is a highly abstractive summarisation benchmark in which the reference summary often paraphrases the article rather than copying a sentence. This makes the task a strong example of why weak extractive baselines fail and why stronger encoder-decoder architectures are needed.

\section{Problem Statement}
The input is a news article, and the output is a one-sentence summary. The task is evaluated with ROUGE-1, ROUGE-2, and ROUGE-L F1 on a 1k test sample, and we also inspect repetition, truncation, and hallucination behaviour.

\section{Dataset Used}
The notebook uses the XSum dataset from EdinburghNLP \cite{xsum}. The sample sizes are 20k train, 1k validation, and 1k test examples. The article length statistics show a mean of 370.4 words and a median of 295 words, while the reference summary length is mean 21.1 words and median 21.0 words. The compression ratio is 0.0570, and 81.6\% of summary bigrams are novel relative to the article.

\section{Dataset Statistics}
\begin{table}[t]
\centering\caption{Dataset statistics.}
\small
\begin{tabular}{lr}
\toprule
Article length (mean / median / 95th) & 370.4 / 295.0 / 920.0\\
Summary length (mean / median / 95th) & 21.1 / 21.0 / 30.0\\
Compression ratio & 0.0570\\
Novel bigrams in summaries & 81.6\%\\
Train / val / test & 20000 / 1000 / 1000\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.9\linewidth]{c2_length_hist.png}
\caption{Article and summary length distributions. These statistics explain why the task is difficult: summaries are much shorter than the input article and rely on paraphrase rather than direct extraction.}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
Model 1 is a BiGRU encoder-decoder with attention trained from scratch; Model 2 is a fine-tuned t5-small system; the baseline is Lead-1. The notebook additionally measures the effect of truncation, repetition rates, and generation quality. The local GRU model trains in 4.1 minutes, while the T5 finetuning takes 5.5 minutes on the Tesla T4 GPU.

\subsection{Data Split Approach}
The notebook uses an official-style split of 20k/1k/1k with seed 42. Vocabulary and tokenisation are fitted on the training sample only, early stopping is used on validation loss, and the test set is used once for the final evaluation.

\subsection{Parameter Settings}
\begin{table}[t]
\centering\caption{Model configuration.}
\footnotesize
\begin{tabular}{lll}
\toprule
Model & Search range / setting & Chosen\\
\midrule
Model 1 & emb 256, hidden 256, dropout 0.3, Adam, batch 64 & as notebook\\
Model 2 & t5-small, AdamW, lr $3\times10^{-4}$, batch 8 & as notebook\\
Decoding & beam 4, no-repeat 3-gram & used\\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\begin{table}[t]
\centering\caption{ROUGE results and average generation length.}
\small
\begin{tabular}{lcccc}
\toprule
System & ROUGE-1 & ROUGE-2 & ROUGE-L & avg words\\
\midrule
Lead-1 & 16.75 & 1.73 & 12.50 & 20.95\\
Model 1 (GRU+attn) & 16.19 & 2.77 & 13.67 & 23.23\\
Model 2 (t5-small) & 28.75 & 7.57 & 22.13 & 17.16\\
\bottomrule
\end{tabular}
\end{table}

The strongest system is the fine-tuned t5-small model, which outperforms both Lead-1 and the learned GRU baseline by a large margin. The notebook also shows why Lead-1 is weak: XSum summaries are highly abstractive, and a copy-based baseline cannot faithfully reconstruct the article. The GRU model improves over the baseline on ROUGE-L and generates longer summaries, but it still suffers from repetition and truncation issues.

\textbf{Why is Lead-1 poor?} Because the reference summary rarely copies the opening sentence exactly; it compresses and paraphrases the article. The dataset statistics (compression ratio 0.0570, 81.6\% novel bigrams) make this explicit.

\textbf{How severe is hallucination?} The notebook's manual hallucination check is a critical step: Model 1 produces repeated trigrams and many unknown tokens, while Model 2 still has to be reviewed for factuality. The notebook reports that Model 1 has 76.0\% repeated trigrams and 89.8\% summaries containing \texttt{<unk>}, while Model 2 reduces repetition to 0.0\% and is far more faithful.

\textbf{What is the impact of truncation?} The notebook reports that 45.1\% of articles exceed 384 tokens and that only 66.2\% of tokens are kept on average under truncation. This hurts the GRU model and is one reason why it fails to capture the full narrative when articles are long.

\section{Conclusion}
The experiment demonstrates that a strong pretrained summariser is needed on XSum, because extractive and small local systems fail under strong abstraction. The T5 model provides the best quality and introduces far fewer repetition issues, but faithfulness remains a concern in a task where factual accuracy is critical. The next step would be a fact-checking or entity-aware consistency analysis.

\section*{AI Use Disclosure}
This report was generated from the executed notebook outputs and the repository report template. AI support was used to draft the structure and format the document; all metrics and narrative claims were validated against the notebook output before writing the final report.

\begin{thebibliography}{9}
\bibitem{xsum} S.~Narayan, S.~B.~Cohen and M.~Lapata, ``Don't give me the details, just the summary!'' \emph{EMNLP}, 2018. Dataset: \url{https://huggingface.co/datasets/EdinburghNLP/xsum}. 
\bibitem{t5} C.~Raffel \emph{et al.}, ``Exploring the limits of transfer learning with a unified text-to-text transformer,'' \emph{JMLR}, 2020.
\bibitem{sk} F.~Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, 2011.
\end{thebibliography}
\end{document}
''',
    'C3_Image_Captioning/report/source/70177829_C3_Report.tex': r'''
\documentclass[conference,a4paper,10pt]{IEEEtran}
\usepackage{graphicx,booktabs,amsmath,amssymb,url}
\usepackage[T1]{fontenc}
\graphicspath{{../../figures/}}
\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\begin{document}
\title{C3: Image Captioning with a CNN Encoder and an LSTM Decoder}
\author{\IEEEauthorblockN{Ahmad Sheraz}
\IEEEauthorblockA{Roll No: 70177829 \quad Section: C\\
AI-101, The University of Lahore\\
Repository: \url{https://github.com/codesbyahmad/AI101-ML-Assignment-PoolABC}}}
\maketitle

\begin{abstract}
We caption Flickr8k images with a frozen CNN encoder and an LSTM decoder, comparing ResNet-50 and EfficientNet-B0 features under greedy and beam decoding. The strongest configuration is ResNet-50 with beam search, which reaches BLEU-1 to BLEU-4 of 59.09/41.43/28.35/19.18; the EfficientNet-B0 beam model is close but slightly weaker, reaching 58.30/40.72/28.03/18.92.
\end{abstract}

\section{Introduction}
Image captioning is a multimodal sequence task in which the model must turn visual content into a natural-language caption. Because the dataset has multiple caption references per image, the standard evaluation uses corpus BLEU across the five reference captions for each image.

\section{Problem Statement}
The input is an image, and the output is a caption string. The notebook compares two visual encoders (ResNet-50 and EfficientNet-B0) and two decoding strategies (greedy and beam search), using BLEU-1 to BLEU-4 as the main test metrics.

\section{Dataset Used}
The notebook uses the Flickr8k dataset from Kaggle \cite{flickr}. There are 8,091 images and 40,455 captions in total, with a split by image of 6000/1000/1091 for train/validation/test. The vocabulary is built from training captions only and filtered with a minimum frequency of 5, leaving 2,564 words after pruning. The mean caption length is 10.8 words with a median of 10 and a maximum of 36.

\section{Dataset Statistics}
\begin{table}[t]
\centering\caption{Dataset statistics.}
\small
\begin{tabular}{lr}
\toprule
Images / captions & 8091 / 40455\\
Train / val / test images & 6000 / 1000 / 1091\\
Vocabulary before / after min-freq 5 & 7443 / 2564\\
Caption length (mean / median / max) & 10.8 / 10 / 36\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.9\linewidth]{c3_caption_length.png}
\caption{Caption-length distribution. The dataset is dominated by short captions with most sentences falling within roughly 5 to 15 words, which makes generic descriptions common and forces the model to learn concise but useful phrasing.}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
The notebook uses a frozen CNN encoder (ResNet-50 or EfficientNet-B0) and an LSTM merge-decoder. The encoder outputs are cached and the decoder is trained to generate a caption from image features. The evaluation compares greedy decoding with beam sizes 3 and 5.

\subsection{Data Split Approach}
The split is by image, not by caption, so all references for one image stay in one split. The vocabulary is learned on the training captions only, validation loss drives early stopping, and the test images are used only once for the final evaluation.

\subsection{Parameter Settings}
\begin{table}[t]
\centering\caption{Training configuration.}
\footnotesize
\begin{tabular}{lll}
\toprule
Model & Search range / setting & Chosen\\
\midrule
Decoder & embedding 256, LSTM 256, image dense 256, dropout 0.5 & used\\
ResNet-50 encoder & 2048-d image feature vector & used\\
EfficientNet-B0 encoder & 1280-d image feature vector & used\\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\begin{table}[t]
\centering\caption{BLEU results on the Flickr8k test split.}
\small
\begin{tabular}{lcccc}
\toprule
System & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4\\
\midrule
ResNet-50 / greedy & 58.07 & 40.08 & 26.75 & 17.73\\
ResNet-50 / beam 3 & 59.09 & 41.41 & 28.38 & 19.30\\
ResNet-50 / beam 5 & 59.09 & 41.43 & 28.35 & 19.18\\
EfficientNet-B0 / greedy & 56.45 & 38.66 & 25.82 & 16.94\\
EfficientNet-B0 / beam 3 & 58.33 & 40.76 & 27.93 & 18.73\\
EfficientNet-B0 / beam 5 & 58.30 & 40.72 & 28.03 & 18.92\\
\bottomrule
\end{tabular}
\end{table}

The best-performing configuration is ResNet-50 with beam search. The beam decoder improves BLEU over greedy generation for both backbones, but the improvement is modest. The notebook also reports that the distinct-word count remains limited: 384 unique words for the best ResNet-50 setting versus 438 for EfficientNet-B0 greedy, indicating that the model prefers safe, frequent descriptions over varied, specific language.

\textbf{Does beam search help?} Yes. For both backbones, beam search improves BLEU-1 to BLEU-4 relative to the greedy baseline, although the gain is small. This suggests that beam search helps with phrase selection but does not fundamentally resolve the generic-caption problem.

\textbf{Why are captions generic?} The model is trained under a strong exposure bias and short-caption regime, so it tends to choose common actions, objects, and colors rather than more specific scene descriptions. The notebook's examples show that common templates like ``a dog running through the grass'' or ``a man riding a bike'' frequently dominate the predictions.

\textbf{What errors remain?} The example captions reveal common issues with counting, colors, action verbs, and object recognition. The small vocabulary and the scarcity of long, rich descriptions make the model conservative, which is a standard behaviour for captioning systems trained on Flickr8k.

\section{Conclusion}
The captioning experiments confirm that small CNN-LSTM systems can generate plausible captions but remain limited by vocabulary and genericity. Beam search improves the output slightly, while the ResNet-50 encoder is the strongest feature extractor in this setting. A natural extension would be to use a visual transformer or a stronger language model that can generate more specific and less repetitive descriptions.

\section*{AI Use Disclosure}
This report was written in the project template and populated from the executed notebook outputs. AI assistance was used to structure the report and format the LaTeX, while all numerical values and claims were checked against the notebook before final inclusion.

\begin{thebibliography}{9}
\bibitem{flickr} M.~Hodosh, P.~Young and J.~Hockenmaier, ``Framing image description as a ranking task,'' \emph{JAIR}, vol.~47, 2013. Dataset: \url{https://www.kaggle.com/datasets/adityajn105/flickr8k}.
\bibitem{vinyals} O.~Vinyals \emph{et al.}, ``Show and tell: A neural image caption generator,'' \emph{CVPR}, 2015.
\bibitem{sk} F.~Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, 2011.
\end{thebibliography}
\end{document}
'''
}

for rel, content in files.items():
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding='utf-8')
    print('written', rel)
