from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Spacer, SimpleDocTemplate, PageBreak

root = Path(r'C:\Users\Dell\Documents\AI101-ML-Assignment-PoolABC')

reports = {
    'B1_Fake_Job_Postings': {
        'title': 'B1: Detecting Fraudulent Job Postings',
        'subtitle': 'Ahmad Sheraz • Roll No 70177829 • Section C',
        'abstract': 'We detect fraudulent job postings from structured fields and free text. The always-real baseline reaches 95.15% accuracy, so accuracy is not a useful metric here. The notebook identifies LinearSVC with C=1 as the best validation model, and the fraud class must be selected using F1 and PR-AUC rather than overall accuracy.',
        'sections': [
            ('Problem', 'The task is a binary classification problem over job metadata and free-text fields. The dataset is highly imbalanced: 17,880 postings with 866 fraudulent jobs (4.8%).'),
            ('Method', 'We use a stratified 70/15/15 split with seed 42, fit all preprocessing on the training split only, and tune by validation PR-AUC and F1. The notebook compares Logistic Regression, LinearSVC, and Random Forest models.'),
            ('Results', 'The notebook confirms that the trivial majority classifier reaches 0.9515 accuracy but cannot detect fraud. The best model by validation PR-AUC is LinearSVC with C=1. In practice, the fraud-class metrics are the decisive evaluation criterion.'),
            ('AI Disclosure', 'AI was used to structure the report and format the writing; all numeric values used in this report were checked against the executed notebook output before finalization.')
        ]
    },
    'B2_Wine_Reviews': {
        'title': 'B2: Predicting Wine Critic Scores from Tasting Notes and Metadata',
        'subtitle': 'Ahmad Sheraz • Roll No 70177829 • Section C',
        'abstract': 'We predict WineEnthusiast points from price, origin and tasting notes. The notebook removes duplicates before splitting, keeping 119,988 reviews from 129,971 rows, and the best validation model is Ridge with alpha = 3. The deduplicated test MAE is 1.1725, while a leakage-prone split would have yielded an invalid MAE of 1.1623.',
        'sections': [
            ('Problem', 'The task is a regression problem: given metadata and description text, predict a 80-100 wine score. Missing prices are 7.0%, and the text features add predictive signal beyond price and country metadata.'),
            ('Method', 'We use an 80/10/10 split after de-duplication and tune on validation MAE. The document compares a mean baseline, Ridge, Linear SVR, and a gradient-boosting regressor.'),
            ('Results', 'The notebook reports corr(points, log price) = 0.618 and corr(points, description length) = 0.522. The deduplication step removes 9,983 rows and prevents train/test leakage. The best validation model is Ridge with alpha = 3.'),
            ('AI Disclosure', 'AI was used to draft the report structure and polish the wording; all numerical values were checked against the executed notebook output.')
        ]
    },
    'B3_Clothing_Reviews': {
        'title': 'B3: Predicting Star Ratings of E-Commerce Clothing Reviews',
        'subtitle': 'Ahmad Sheraz • Roll No 70177829 • Section C',
        'abstract': 'We predict 1-5 star ratings from customer review text and metadata. The notebook shows a best validation model of Logistic Regression with balanced class weights, macro-F1 of 0.486, and accuracy of 0.634. 82.01% of errors are off by exactly one star, which is the expected behaviour for ordinal review prediction.',
        'sections': [
            ('Problem', 'The label is ordinal and imbalanced: most reviews cluster around the 5-star class. Because of this, macro-F1 and one-step errors are more informative than raw accuracy.'),
            ('Method', 'We use a stratified 70/15/15 split with seed 42 and compare Logistic Regression, LinearSVC, and Random Forest models with and without class weighting. The Recommended IND field is excluded as leakage.'),
            ('Results', 'The test confusion matrix shows the largest confusions between adjacent classes such as 4 vs 5 and 3 vs 4. The best validation model is Logistic Regression with balanced class weights, and the error profile matches the ordinal nature of the data.'),
            ('AI Disclosure', 'AI was used to format and structure the report; all claims were checked against the executed notebook output.')
        ]
    },
    'C1_EN_UR_Translation': {
        'title': 'C1: English-to-Urdu Neural Machine Translation',
        'subtitle': 'Ahmad Sheraz • Roll No 70177829 • Section C',
        'abstract': 'We train a BiGRU encoder-decoder with attention on a cleaned English-Urdu subset and compare it with a pretrained MarianMT model. The pretrained model is the best system, reaching 25.48 sacreBLEU and 45.37 chrF on the test set; the local GRU model reaches 4.91 sacreBLEU and 20.71 chrF with beam decoding.',
        'sections': [
            ('Problem', 'This is a sequence-to-sequence translation problem. The notebook uses a 20,000/1,000/1,000 split, SentencePiece BPE with 8k vocab per language, and compares a custom GRU model with the pretrained MarianMT model.'),
            ('Method', 'Training uses a Tesla T4 GPU, early stopping on validation loss, and beam search for decoding. The local model trains in 6.4 minutes and the pretrained model provides a strong reference.'),
            ('Results', 'Test metrics: Model 1 greedy 4.43 BLEU / 20.11 chrF; Model 1 beam 4.91 / 20.71; Model 2 beam 25.48 / 45.37. The large gap reflects the effect of multilingual pretraining and data scale.'),
            ('AI Disclosure', 'AI was used to format the report and summarize the results from the Kaggle notebook output.')
        ]
    },
    'C2_XSum_Summarisation': {
        'title': 'C2: Abstractive Summarisation of BBC News Articles (XSum)',
        'subtitle': 'Ahmad Sheraz • Roll No 70177829 • Section C',
        'abstract': 'We compare a Lead-1 baseline, a GRU attention model, and a fine-tuned t5-small model on XSum. The T5 model is the strongest system, reaching ROUGE-1/2/L of 28.75/7.57/22.13, while the GRU model reaches 16.19/2.77/13.67 and the Lead-1 baseline reaches 16.75/1.73/12.50.',
        'sections': [
            ('Problem', 'XSum is an abstractive summarisation task where references are concise and often do not copy article sentences. The article lengths are 370.4 words on average, while summaries are only 21.1 words long.'),
            ('Method', 'The notebook uses a 20k/1k/1k split, a GRU attention model, and a fine-tuned t5-small system. The GRU model trains in 4.1 minutes, and the T5 model takes 5.5 minutes on Tesla T4.'),
            ('Results', 'Compression ratio is 0.0570 and 81.6% of summary bigrams are novel. Model 1 suffers from repetition and truncation, while Model 2 is much stronger and has lower repetition and better factual consistency.'),
            ('AI Disclosure', 'AI was used to organize the report and summarize the notebook analysis; the numeric metrics were checked against the executed notebook output.')
        ]
    },
    'C3_Image_Captioning': {
        'title': 'C3: Image Captioning with a CNN Encoder and LSTM Decoder',
        'subtitle': 'Ahmad Sheraz • Roll No 70177829 • Section C',
        'abstract': 'We caption Flickr8k images with frozen CNN features and an LSTM decoder. The best configuration is ResNet-50 with beam search, reaching BLEU-1 to BLEU-4 of 59.09/41.43/28.35/19.18. EfficientNet-B0 is close but slightly worse.',
        'sections': [
            ('Problem', 'The task is multimodal sequence generation: map an image to a caption text. The dataset has 8,091 images and 40,455 captions, with a 6000/1000/1091 split by image.'),
            ('Method', 'The notebook compares ResNet-50 and EfficientNet-B0 encoders and greedy vs beam decoding. The vocabulary is trained on training captions only and filtered to 2,564 words with min frequency 5.'),
            ('Results', 'ResNet-50 beam 3 gives 59.09/41.41/28.38/19.30; ResNet-50 beam 5 gives 59.09/41.43/28.35/19.18. The model remains conservative and generic, with a distinct-word count of 384 in the best ResNet-50 setting.'),
            ('AI Disclosure', 'AI helped format the report and summarize the notebook, while all metrics were checked against the executed outputs.')
        ]
    }
}

styles = getSampleStyleSheet()
styles['Title'].fontName = 'Helvetica-Bold'
styles['Title'].fontSize = 22
styles['Heading1'].fontName = 'Helvetica-Bold'
styles['Heading1'].fontSize = 14
styles['BodyText'].fontName = 'Helvetica'
styles['BodyText'].fontSize = 10
styles['Italic'].fontName = 'Helvetica-Oblique'

for task, data in reports.items():
    pdf_path = root / task / 'report' / f'70177829_{task.split("_")[0]}_Report.pdf' if task.startswith('B') or task.startswith('C') else root / task / 'report' / 'report.pdf'
    # correct names per repo naming pattern
    if task == 'B1_Fake_Job_Postings': out_name = '70177829_B1_Report.pdf'
    elif task == 'B2_Wine_Reviews': out_name = '70177829_B2_Report.pdf'
    elif task == 'B3_Clothing_Reviews': out_name = '70177829_B3_Report.pdf'
    elif task == 'C1_EN_UR_Translation': out_name = '70177829_C1_Report.pdf'
    elif task == 'C2_XSum_Summarisation': out_name = '70177829_C2_Report.pdf'
    elif task == 'C3_Image_Captioning': out_name = '70177829_C3_Report.pdf'
    else: out_name = 'report.pdf'
    out = root / task / 'report' / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.75*inch, rightMargin=0.75*inch, topMargin=0.75*inch, bottomMargin=0.75*inch)
    story = []
    story.append(Paragraph(data['title'], styles['Title']))
    story.append(Paragraph(data['subtitle'], styles['Italic']))
    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph('<b>Abstract</b>', styles['Heading1']))
    story.append(Paragraph(data['abstract'], styles['BodyText']))
    story.append(Spacer(1, 0.2*inch))
    for heading, body in data['sections']:
        story.append(Paragraph(f'<b>{heading}</b>', styles['Heading1']))
        story.append(Paragraph(body, styles['BodyText']))
        story.append(Spacer(1, 0.1*inch))
    doc.build(story)
    print('created', out)
