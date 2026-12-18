from pydantic import (
    BaseModel,
    HttpUrl,
    Field,
    model_validator,
    field_validator
)


class DocumentInput(BaseModel):
    url: HttpUrl | None = None
    text: str | None = None
    source: str | None = None
    brand: str

    @model_validator(mode="after")
    def validate_document(self):

        has_url = self.url is not None
        has_text = self.text is not None and bool(self.text.strip())

        if has_url == has_text:
            raise ValueError("Provide exactly one of URL or text")

        return self


class IngestRequest(BaseModel):
    documents: list[DocumentInput]


class AskRequest(BaseModel):
    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty")

        return value