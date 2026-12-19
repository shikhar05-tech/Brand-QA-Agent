
import httpx
from bs4 import BeautifulSoup


async def load_document(url: str = None, text: str = None) -> str:

    # Case 1: Raw text is provided
    if text:
        return text.strip()

    # Case 2: URL is provided
    if url:

        headers = {
            "User-Agent": "BrandQAAgent/1.0 (document ingestion application)",
            "Accept": "text/html,application/xhtml+xml"
        }

        async with httpx.AsyncClient(
            timeout=20.0,
            headers=headers,
            follow_redirects=True
        ) as client:

            response = await client.get(url)
            response.raise_for_status()

        # Parse HTML content
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unnecessary HTML elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Extract readable text
        content = soup.get_text(separator=" ", strip=True)

        if not content:
            raise ValueError("No readable content found at the URL")

        return content

    raise ValueError("Either URL or text must be provided")
