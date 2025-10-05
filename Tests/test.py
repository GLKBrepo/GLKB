import spacy
import scispacy
from scispacy.abbreviation import AbbreviationDetector

nlp = spacy.load("en_core_sci_sm")
nlp.add_pipe("abbreviation_detector")

text = "Myeloid derived suppressor cells (MDSC) are immature myeloid cells with immunosuppressive activity."

doc = nlp(text)
for ent in doc.ents:
    print(ent.text, ent.label_)
