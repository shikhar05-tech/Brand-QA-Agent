from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text: str) -> list[str]:

    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = splitter.split_text(text)

    return chunks