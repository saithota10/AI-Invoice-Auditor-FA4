EXTRACTION_PROMPT = """Extract all invoice data from the following text. Return a JSON object with:
- invoice_number
- invoice_date (ISO format YYYY-MM-DD)
- vendor_name
- vendor_id (if present)
- po_number
- billing_address
- currency (3-letter code)
- line_items (list of objects with: item_code, description, qty, unit_price, amount)
- subtotal
- tax_amount
- total_amount
- due_date (ISO format if present)

If a field is not found, use empty string for text or 0 for numbers.

Invoice text:
{text}"""

EXTRACTION_IMAGE_PROMPT = """Extract all invoice data from this scanned invoice image. Return a JSON object with:
- invoice_number
- invoice_date (ISO format YYYY-MM-DD)
- vendor_name
- vendor_id (if present)
- po_number
- billing_address
- currency (3-letter code)
- line_items (list of objects with: item_code, description, qty, unit_price, amount)
- subtotal
- tax_amount
- total_amount
- due_date (ISO format if present)

If a field is not found, use empty string for text or 0 for numbers.
Respond with valid JSON only."""

TRANSLATION_PROMPT = """Translate the following invoice text from {source_language} to English.
Preserve all numbers, codes, dates, and formatting exactly as they appear.
Only translate natural language text.

Text:
{text}"""

TRANSLATION_CONFIDENCE_PROMPT = """Rate the translation confidence for the following original and translated invoice texts.
Return a JSON object with:
- confidence: float between 0 and 1
- notes: brief explanation

Original ({source_language}):
{original}

Translated (English):
{translated}"""

VALIDATION_REPORT_PROMPT = """Generate a detailed validation report for this invoice audit.

Invoice Data:
{invoice_data}

Validation Results:
{validation_results}

Generate a professional report in markdown format covering:
1. Invoice Summary
2. Missing Fields
3. Line-Item Discrepancies
4. Translation Confidence
5. Final Recommendation (Approve / Reject / Review)"""

RAG_GENERATION_PROMPT = """Answer the user's question using ONLY the provided context from invoice documents.
If the context doesn't contain enough information to answer, say so clearly.

Context:
{context}

Question: {query}

Provide a clear, concise answer based on the context above."""

RAG_RELEVANCE_PROMPT = """Evaluate the relevance of this answer to the original question.
Return a JSON object with:
- answer_relevance: float 0-1 (how well the answer addresses the question)
- context_relevance: float 0-1 (how relevant the retrieved context is)
- groundedness: float 0-1 (how well the answer is supported by the context)
- explanation: brief reasoning

Question: {query}
Context: {context}
Answer: {answer}"""
