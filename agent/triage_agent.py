import os
import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv
from openai import OpenAI
from langsmith.wrappers import wrap_openai
from ingestion.database import get_conn
from pydantic import BaseModel,Field
from pydantic import ValidationError
from monitoring import track
from config import CHAT_SETTINGS

load_dotenv()
client =wrap_openai(OpenAI(api_key=os.getenv('OPENAI_API_KEY')))

class TicketExtraction(BaseModel):
    username: str = Field(default="", description="The user's full name. Empty string if not provided.")
    contact_no: str = Field(default="", description="The user's phone or email. Empty string if not provided.")
    urgency: Literal["Low", "Medium", "High"] = Field(description="Infer from severity if unstated.")
    case_history: str = Field(description="A detailed summary of the user's issue.")

class ITSupportTicket(BaseModel):
    username: str = Field(default="", description="The user's full name. Empty string if not provided.")
    contact_no: str = Field(default="", description="The user's phone number or email. Empty string if not provided.")
    urgency: Literal["Low", "Medium", "High"] = Field(
        description="Issue importance. Infer from severity if the user didn't state it."
    )
    case_history: str = Field(description="A detailed summary of the user's issue.")

    @field_validator("username", "contact_no", "case_history")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()

    @field_validator("contact_no")
    @classmethod
    def valid_contact(cls, v: str) -> str:
        if not v:                             
            return v
        is_email = bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", v))
        is_phone = bool(re.fullmatch(r"[\d+\-()\s]{7,}", v))
        if not (is_email or is_phone):
            raise ValueError(f"'{v}' is not a valid email or phone number")
        return v

    def missing_fields(self) -> list[str]:
        gaps = []
        if not self.username:
            gaps.append("name")
        if not self.contact_no:
            gaps.append("contact")
        return gaps

def save_ticket_neon(ticket:ITSupportTicket)->str:
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO support_tickets (username,contact_no,urgency,case_history)
        VALUES (%s,%s,%s,%s)
        RETURNING ticket_number
        """,
        (ticket.username,ticket.contact_no,ticket.urgency,ticket.case_history,)
    )
    ticket_number = cursor.fetchone()[0]
    conn.commit()
    cursor.close()
    return str(ticket_number)

def escalate_ticket_data(escalation_history:list)->ITSupportTicket:
    history_text = "\n".join([f"{msg['role'].capitalize()} : {msg['content']}" for msg in escalation_history])

    system_prompt = """
    You are an IT triage Agent. Extract the user's information and issue details to generate a ticket.

    IMPORTANT: The LAST user message is the issue to log. Earlier messages are background
    context only — summarise the CURRENT issue, never an earlier topic.

    - If the user did NOT give their name, set username to an empty string.
    - If the user did NOT give a contact number or email, set contact_no to an empty string.
    - If urgency is not stated, infer it from the severity of the issue.
    Never invent a name or contact.
    """
    response = client.chat.completions.parse(
        **CHAT_SETTINGS,
        messages=[
            {"role":"developer","content":system_prompt},
            {"role":"user","content":history_text}
            ],
        response_format=TicketExtraction
    )
    track(response)
    raw = response.choices[0].message.parsed

    try:
        return ITSupportTicket(**raw.model_dump())
    except ValidationError:
        data = raw.model_dump()
        data['contact_no'] = ""
        return ITSupportTicket(**data)

def check_ticket_status(ticket_number:str)->str:
    print(f"ticket_number passed: {ticket_number}")
    if not ticket_number.strip():
        return "No ticket number provided."
    cursor=get_conn().cursor()
    try:
        cursor.execute(
            """
            SELECT status, urgency, created_at,case_history
            FROM support_tickets
            WHERE ticket_number = %s
            """,
            (ticket_number,)
        )
        result = cursor.fetchone()
        cursor.close()
        if result:
            status,urgency,created_at,case_history = result
            return (
                    f"**Ticket Details Found ({ticket_number}):**\n"
                    f"- **Status:** {status}\n"
                    f"- **Urgency:** {urgency}\n"
                    f"- **Logged On:** {created_at.strftime('%Y-%m-%d %H:%M')}\n"
                    f"- **Issue Summary:** {case_history}"
                )        
        else:
            return f"Please provide a vaild ticket number. (e.g.INC1001) "
        
    except Exception as e:
        cursor.close()
        return f" Error retrieving ticket: {e}"

