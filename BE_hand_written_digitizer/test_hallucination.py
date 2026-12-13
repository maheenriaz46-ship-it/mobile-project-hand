import sys
sys.path.insert(0, '.')
from app.ocr_components.region_preparation import looks_like_sequence_hallucination

tests = [
    ('R1', 'of 2 special labels , " ... . "'),
    ('R2', 'is the Non-parametric ... . It does not assume any fixed shape or'),
    ('R6', 'in Spanish States . July 1951 . "'),
]
for name, t in tests:
    result = looks_like_sequence_hallucination(t)
    print(f"{name}: hallucination={result!r}  text={t!r}")
