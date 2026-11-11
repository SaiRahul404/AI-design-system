"""Generate the two binary corpus documents (PDF and DOCX) from text kept in this file,
so their content is known exactly and the golden set can quote it.   python eval/make_binary_docs.py
"""

from pathlib import Path

import docx
import pymupdf

CORPUS = Path(__file__).parent / "corpus"

IT_RUNBOOK = {
    "title": "IT Support Runbook",
    "sections": [
        ("Laptop Replacement", [
            "For damaged or malfunctioning equipment, raise an incident in ServiceNow under the Hardware category.",
            "A replacement laptop is issued within 2 business days. Return the old device to the IT desk on floor 2.",
        ]),
        ("Password Reset", [
            "Reset your password at the self-service portal id.northwind.io. Passwords expire every 90 days.",
            "A new password must have at least 14 characters and cannot reuse any of your last 5 passwords.",
        ]),
        ("VPN Troubleshooting", [
            "The company VPN uses WireGuard. Error NW-VPN-02 means your device certificate has expired.",
            "To fix error NW-VPN-02, re-enroll the device in the Northwind Device Manager and restart the VPN client.",
        ]),
        ("Lost or Stolen Devices", [
            "Report a lost or stolen device to the security team within 1 hour by calling the security hotline.",
            "IT will lock and remotely wipe the device. A police report is required for stolen devices.",
        ]),
    ],
}

TRAVEL_POLICY = {
    "title": "Travel and Expense Policy",
    "sections": [
        ("Flights", [
            "Book economy class for flights under 6 hours. Premium economy is allowed for flights of 6 hours or longer.",
            "All flights must be booked through Halcyon Travel, the company travel agency.",
        ]),
        ("Hotels", [
            "The hotel limit is 180 USD per night. In London and New York the limit is 250 USD per night.",
        ]),
        ("Business Meals", [
            "The per-head cap for client hospitality is 75 USD. Alcohol is reimbursed only at client dinners.",
            "Itemised receipts and the names of all attendees must be included with the claim.",
        ]),
        ("Claims", [
            "Submit expense claims within 30 days of the expense. Late claims need approval from Finance.",
            "Private car use is reimbursed at 0.58 USD per mile.",
        ]),
    ],
}


def make_pdf(spec: dict, path: Path) -> None:
    doc = pymupdf.open()
    for i, (heading, paragraphs) in enumerate(spec["sections"]):
        page = doc.new_page()
        title = f"<h1>{spec['title']}</h1>" if i == 0 else ""
        body = "".join(f"<p>{p}</p>" for p in paragraphs)
        page.insert_htmlbox(pymupdf.Rect(72, 72, 540, 770), f"{title}<h2>{heading}</h2>{body}")
    doc.save(path)
    doc.close()


def make_docx(spec: dict, path: Path) -> None:
    d = docx.Document()
    d.add_heading(spec["title"], level=1)
    for heading, paragraphs in spec["sections"]:
        d.add_heading(heading, level=2)
        for p in paragraphs:
            d.add_paragraph(p)
    d.save(path)


def main() -> None:
    make_pdf(IT_RUNBOOK, CORPUS / "it-runbook.pdf")
    make_docx(TRAVEL_POLICY, CORPUS / "travel-expense-policy.docx")
    print("wrote it-runbook.pdf and travel-expense-policy.docx")


if __name__ == "__main__":
    main()
