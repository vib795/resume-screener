# Optional Presidio-based PII masking
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    _analyzer = AnalyzerEngine()
    _anonymizer = AnonymizerEngine()
except Exception:
    _analyzer = None
    _anonymizer = None

def mask(text: str) -> str:
    if not _analyzer or not _anonymizer:
        return text
    results = _analyzer.analyze(text=text, entities=["EMAIL_ADDRESS","PHONE_NUMBER","PERSON","LOCATION"], language='en')
    anonymized = _anonymizer.anonymize(text=text, analyzer_results=results)
    return anonymized.text
