"""Source of truth for the evaluation set. Run it to regenerate dataset.jsonl.

Reference answers were drafted from the page images / text of the five UBL policy wordings.
Each item records its source pages and short verbatim evidence passages, so every answer
can be checked by hand. Team members should verify each one before submission.
"""
import json
from collections import Counter
from pathlib import Path

M = "motor-insurance-policy-wording"
H = "home-insurance-policy-wording"
P = "personal-accident-insurance-policy-wording"
D = "domestic-air-travel-policy-wording"
I = "policy-wording-scheduleex-countries"

ITEMS = []


def add(category, question, answer, *refs):
    """refs: (doc_id, page, evidence passage)."""
    ITEMS.append({
        "id": f"q{len(ITEMS) + 1:02d}",
        "category": category,
        "question": question,
        "reference_answer": answer,
        "sources": [{"doc_id": d, "page": p} for d, p, _ in refs],
        "evidence": [e for _, _, e in refs],
        "answerable": category not in ("unanswerable", "irrelevant"),
    })


# ---------------------------------------------------------------- simple factual
add("simple", "What risks are covered under the motor insurance policy?",
    "Section 1 covers loss of or damage to the motor car and its accessories by accidental external means; fire, "
    "external explosion, self-ignition, lightning or frost; burglary, house-breaking or theft; malicious act; riot "
    "and strike; flood, hail, wind, hurricane, cyclone, tornado or typhoon; earthquake, volcanic eruption or other "
    "convulsion of nature; and while in transit by air, road, rail, inland waterway, lift or elevator. Section II "
    "covers third-party liability and Section III covers limited medical expenses.",
    (M, 1, "indemnify the insured against loss of or damage to the Motor Car"),
    (M, 1, "flood, hail, wind, hurricane, cyclone, tornado, or typhoon"))
add("simple", "What is the maximum amount paid for medical expenses per accident under the private car policy?",
    "Reasonable medical expenses up to Rs. 700 for any one accident, for bodily injury sustained by the insured or "
    "any occupant of the motor car.",
    (M, 1, "reasonable medical expenses not exceeding Rs. 700 in respect of any one accident"))
add("simple", "What depreciation rate applies to replacement parts for a car that is 13 to 24 months old?",
    "20 percent. Depreciation is charged from the year of manufacture, not the year of registration.",
    (M, 3, "following rates of depreciation will be applied on all replacements"))
add("simple", "How much will the motor insurer pay for protection and removal of a disabled car to the repairer?",
    "The reasonable cost of protection and removal to the nearest repairers and redelivery, not exceeding Rs. 500 "
    "for any one accident.",
    (M, 1, "reasonable cost of protection and removal to the nearest repairers"))
add("simple", "How many days' notice must the insurer give to cancel the private car policy?",
    "Seven days' notice by registered letter to the insured's last known address, with a pro rata premium refund.",
    (M, 2, "Company may cancel this Policy by sending seven day's notice by registered letter"))
add("simple", "Does motor insurance cover damage caused by flooding?",
    "Yes. Section 1 of the private car policy covers loss of or damage to the motor car and its accessories caused "
    "by flood, hail, wind, hurricane, cyclone, tornado or typhoon.",
    (M, 1, "flood, hail, wind, hurricane, cyclone, tornado, or typhoon"))
add("simple", "What is the deductible for earthquake losses under the home insurance policy?",
    "Each loss caused by earthquake, other than loss or damage by fire so caused, is subject to a deductible of "
    "Rs. 15,000. The clause does not apply to goods stored or lying in the open.",
    (H, 13, "shall be subject to a deductible of Rs.15,000"))
add("simple", "What deductible applies to flood and atmospheric disturbance claims on the home policy?",
    "Rs. 25,000 for each and every loss under the atmospheric disturbance perils.",
    (H, 14, "every loss under the above mentioned perils shall be subject to a deductible of Rs. 25,000"))
add("simple", "What does the home insurance policy mean by flood?",
    "The overflowing or deviation from their normal channels of natural or artificial water courses, and any flow "
    "or accumulation of water on the ground, except water emitted from a water supply main, tap, pipe or valve.",
    (H, 14, "overflowing or deviation from their normal channels of either natural or artificial water courses"))
add("simple", "What is the maximum insured age for international travel insurance?",
    "85 years. COVID-19 coverage has an age limit of 65 years.",
    (I, 1, "Maximum Insured Age"), (I, 19, "Age Limit: 65 years of age For coronavirus"))
add("simple", "What is the maximum duration of a covered domestic air travel trip?",
    "A covered trip must not exceed 7 consecutive days within Pakistan.",
    (D, 1, "maximum duration of anyone Covered Trip must not exceed 7 days"))
add("simple", "What is the limit for loss of passport under international travel insurance?",
    "The company pays the expenses of obtaining a new passport or equivalent consular document up to USD 300.",
    (I, 6, "maximum limit of the expenses for this benefit will be USD 300"))
add("simple", "How much can the company advance if I lose my credit card while abroad?",
    "Up to USD 1,000, to be repaid within 45 days; a valid counter guarantee or deposit is required.",
    (I, 3, "advance funds on behalf of an Insured up to USD 1,000"))
add("simple", "What is the compensation limit for a snatched CNIC or driving licence on a domestic trip?",
    "Not exceeding PKR 1,000, for documents forcibly snatched during the trip.",
    (D, 9, "forcibly snatch whilst on a Trip during the policy period but not exceeding the PKR 1,000"))
add("simple", "Within how many days must an accident be notified under the 24/7 Muhafiz accident insurance?",
    "Written notice must be given within fourteen days of the accident. Loss of sight or amputation occurring more "
    "than fourteen days after the accident must be notified within one calendar month of that loss.",
    (P, 2, "writing shall be given to the Company within fourteen days of the occurrence of the accident"))
add("simple", "What does loss of limb mean under the personal accident insurance?",
    "Loss by physical separation of a hand at or above the wrist, or of a foot at or above the ankle.",
    (P, 1, "means loss by physical separation of hand at or above the wrist or of a foot at or above the ankle"))

# ---------------------------------------------------------- complex / conditional
add("complex", "Under what conditions can I authorise repairs to my car without waiting for the insurer?",
    "Repairs may be authorised if the estimated cost does not exceed Rs. 500, a detailed estimate is furnished to "
    "the company immediately, and the insured gives every assistance to show the repair is necessary and the charge "
    "reasonable.",
    (M, 1, "the estimated cost of such repair does not exceed Rs. 500"))
add("complex", "If my car's declared value is lower than its market value, how is a damage claim paid?",
    "The company's liability for the loss is reduced in the same proportion that the insured's estimate of value "
    "stated in the schedule bears to the market value at the time of loss (including customs duty and sales tax).",
    (M, 3, "reduced in the same proportion which the insured's estimate of value stated in the Schedule"))
add("complex", "Does home insurance cover theft? What conditions apply?",
    "Under the burglary and house breaking endorsement, theft is covered when it follows actual forcible and violent "
    "entry into the insured premises, or is committed by a person (other than employees) concealed there, including "
    "resulting damage. It excludes theft by family, business staff, domestic servants or persons lawfully on the "
    "premises; losses while unoccupied for more than 30 consecutive days without consent; and valuables such as "
    "money, documents and curiosities unless specifically included.",
    (H, 12, "theft consequent upon actual forcible and violent entry upon the said premises"),
    (H, 12, "unoccupied for a period exceeding 30 consecutive days"))
add("complex", "When is rain damage covered under the home insurance atmospheric disturbance clause?",
    "Only when the building concerned is first damaged by hail, snow, wind, hurricane, cyclone, tornado or typhoon "
    "so as to admit rain water into the interior.",
    (H, 14, "as to admit rain water to the interior of the said building"))
add("complex", "What happens to home insurance cover if a premium instalment is paid late?",
    "The cover under the policy stands suspended if any instalment is not received by its scheduled due date.",
    (H, 1, "cover under the policy shall stand suspended, in case any installment is not received"))
add("complex", "Under what conditions does international travel insurance pay for a family member to visit "
    "a hospitalised traveller?",
    "If the insured was travelling alone and is hospitalised for more than seven days, the company pays an economy "
    "air ticket or first class rail ticket for one immediate family member or appointed person from the same country "
    "of residence, plus accommodation up to USD 100 per day for a maximum of 10 days.",
    (I, 5, "hospitalized for more than seven days"), (I, 5, "up to a limit of USD 100 per day for a maximum of 10 days"))
add("complex", "What are the requirements to claim a delayed departure on international travel insurance?",
    "The booked transport must be delayed at least 8 hours due to strike or industrial action, adverse weather, "
    "mechanical breakdown or structural defect. The insured needs written confirmation from the carrier of the actual "
    "departure time and reasons, and original invoices; payment is up to USD 500.",
    (I, 4, "delayed by at least 8 hours"), (I, 4, "written confirmation from the carriers or their agents"))
add("complex", "How long must baggage be missing before it is treated as lost on an international trip, and what "
    "must I submit?",
    "The period set by the carrier, with a minimum of 21 days. The insured must provide a list of contents with "
    "estimated price and purchase date, the carrier's compensation settlement and the carrier's original certificate "
    "or complaint reporting the loss.",
    (I, 3, "with a minimum of 21 days"), (I, 3, "list of the contents including the estimated price and date of purchase"))
add("complex", "On a domestic trip, when will additional expenses for a delayed or cancelled flight be reimbursed?",
    "When the trip is cancelled or delayed by the common carrier for 2 hours from the scheduled time due to "
    "inclement weather, a strike or job action by carrier employees, or equipment failure. Receipts are required "
    "and compensation is limited to the sum covered in the schedule.",
    (D, 7, "cancelled and/ or delayed due to Common Carrier for 2 hours from the scheduled time"))
add("complex", "If I lose my non-dominant arm in an accident abroad, how is the disability indemnity affected?",
    "For injuries to the non-dominant upper limb the indemnity percentages are reduced by 15 percent, except where a "
    "hand amputation is related to a foot amputation.",
    (I, 10, "indemnity percentages for the same shall be reduced by 15 per cent"))
add("complex", "Does the 24/7 Muhafiz accident policy cover parents who travel abroad?",
    "Yes, under Free Voyage, parents are covered for accidental death and permanent disability only, up to the sum "
    "insured, if they are within the maximum age of 60 and the company receives written notice a week earlier with "
    "destination and flight details. Cover runs from take-off to landing.",
    (P, 1, "parents travelling abroad"))

# ------------------------------------------------------------- cross-document
add("cross", "What is the difference between domestic and international travel insurance coverage?",
    "Domestic air travel covers trips within Pakistan outside the city of residence for up to 7 days (maximum age "
    "65), with accidental death and disablement, accidental medical hospitalisation, flight cancellation or delay, "
    "checked baggage, snatched CNIC or licence and laptop. International travel covers trips outside Pakistan for up "
    "to 62 or 92 days (maximum age 85) and includes illness and injury medical expenses, COVID-19, dental, evacuation, "
    "repatriation, trip cancellation, passport loss and assistance services.",
    (D, 2, "Pakistan except the city of residence"), (I, 1, "Outside country of residence (Pakistan)"))
add("cross", "Which policies cover flood damage and which exclude it?",
    "The private car policy covers flood damage to the car, and the home policy covers flood through its atmospheric "
    "disturbance clause. The international travel policy excludes the consequences of extraordinary natural phenomena "
    "including floods.",
    (M, 1, "flood, hail, wind, hurricane, cyclone, tornado, or typhoon"),
    (H, 14, "Flood, which shall mean"),
    (I, 19, "Extraordinary natural phenomena such as floods, earthquakes, landslides"))
add("cross", "Compare how earthquake damage is treated under motor, home and international travel insurance.",
    "Motor covers loss or damage to the car from earthquake. Home covers earthquake only by endorsement for an "
    "additional premium, with a Rs. 15,000 deductible for non-fire earthquake loss. International travel excludes "
    "consequences of earthquakes as an extraordinary natural phenomenon.",
    (M, 1, "earthquake volcanic eruption or other convulsion of nature"),
    (H, 13, "loss or damage occasioned by or through or in consequence of earthquake"),
    (I, 19, "Extraordinary natural phenomena such as floods, earthquakes, landslides"))
add("cross", "How do the motor, home and domestic travel policies treat terrorism?",
    "The motor general exceptions exclude loss connected with terrorism or violence aimed at overthrowing or "
    "influencing the government; the home policy has a terrorism exclusion clause; and domestic air travel excludes "
    "any loss caused by an act of terrorism. In the home and travel wordings the insured bears the burden of proving "
    "otherwise.",
    (H, 4, "does not cover any loss, damage or expense of whatsoever nature directly or indirectly caused by"),
    (D, 12, "in connection with any Act of Terrorism"),
    (M, 2, "influencing of it by terrorism or violence"))
add("cross", "Which policies refer to pregnancy or childbirth exclusions?",
    "The personal accident policy excludes death or injury from childbirth, pregnancy, abortion or miscarriage; "
    "domestic air travel excludes loss caused or aggravated by childbirth or pregnancy; international travel excludes "
    "pregnancy and childbirth, and excludes cancellation claims from childbirth or pregnancy within 2 months of the "
    "estimated delivery date.",
    (P, 2, "venereal disease or insanity, child birth or pregnancy, abortion or miscarriage"),
    (D, 13, "contributed or aggravated or prolonged by childbirth or from pregnancy"),
    (I, 21, "Those derived from pregnancy and childbirth"))
add("cross", "Compare the notice periods for cancelling the motor, domestic travel and personal accident policies.",
    "All three allow the company to cancel with seven days' notice by registered letter, refunding premium for the "
    "unexpired or pro rata period. The motor and domestic travel wordings also let the insured cancel on seven days' "
    "written notice at short period rates.",
    (M, 2, "Company may cancel this Policy by sending seven day's notice by registered letter"),
    (D, 11, "Company may cancel this Policy by serving seven days' notice by registered letter"),
    (P, 2, "by giving seven days notice to the Insured by Registered Letter"))
add("cross", "How do the travel and personal accident policies treat accidents under the influence of alcohol?",
    "All exclude them. Personal accident excludes injury while under the influence of intoxicating liquor or drugs; "
    "domestic travel excludes being under the influence of drugs, alcohol or intoxicants unless prescribed; "
    "international travel excludes accidents while inebriated, defined as blood alcohol above 0.50 grams per 1,000 cc "
    "or being fined or convicted.",
    (P, 2, "under the influence of, or being affected by intoxicating liquor or drug"),
    (D, 12, "being under the influence of drugs, alcohol, or other intoxicants"),
    (I, 11, "blood alcohol level is greater than 0.50"))
add("cross", "What police reporting requirements apply across motor insurance, domestic travel and international "
    "baggage claims?",
    "Motor: in case of theft or criminal act give immediate notice to the police and co-operate. Domestic travel: a "
    "police report within 24 hours for snatched documents (and laptop theft). International baggage: losses must be "
    "reported to police or authorities within 24 hours of discovery or as soon as practicable, with a report.",
    (M, 2, "the Insured shall give immediate notice to the Police"),
    (D, 15, "Police Report obtained within 24 hours of becoming aware of the theft"),
    (I, 4, "Losses which are not reported to the Police or appropriate authorities within 24 hours"))
add("cross", "What other-insurance rules apply under the motor and domestic travel policies?",
    "Both pay only a rateable or reasonable proportion of a loss when another insurance covers the same loss.",
    (M, 2, "shall not be liable to pay or contribute more than its rateable proportion"),
    (D, 10, "shall not be liable to pay or contribute more than its reasonable proportion"))
add("cross", "Under what circumstances can an insurance claim be rejected?",
    "Common grounds include breach of policy terms or conditions, untrue statements or non-disclosure, fraud, excluded "
    "causes such as war, terrorism or intoxication, late notice, and for motor use or driving outside the permitted "
    "limits. Domestic travel voids the policy for misrepresentation and forfeits benefits for fraudulent claims.",
    (D, 10, "null and void and no benefit shall be payable in the event of untrue or incorrect statements"),
    (D, 11, "If any claim is in any respect fraudulent"),
    (M, 2, "conditions precedent to any liability of the Company"))

# ------------------------------------------------------- exclusions / limitations
add("exclusion", "What are the major exclusions under the home insurance policy?",
    "Terrorism; war, civil war, mutiny, rebellion and similar events; consequential or indirect loss; confiscation or "
    "destruction by authorities; nuclear and radioactive causes; goods held in trust, bullion, manuscripts, money, "
    "securities and explosives unless stated; theft by family, staff or servants; and burglary losses while the "
    "premises are unoccupied over 30 days.",
    (H, 4, "does not cover any loss, damage or expense of whatsoever nature directly or indirectly caused by"),
    (H, 8, "Goods held in trust or on commission"),
    (H, 12, "unoccupied for a period exceeding 30 consecutive days"))
add("exclusion", "Which uses of a private car are not covered by the motor policy?",
    "Use for hire or reward, organised racing, pace-making, reliability trial, speed testing, carriage of goods other "
    "than samples in connection with trade or business, and use for any purpose connected with the motor trade.",
    (M, 3, "does not cover use for hire or reward or for organized racing"))
add("exclusion", "Is wear and tear or mechanical breakdown of my car covered?",
    "No. The company does not pay for consequential loss, depreciation, wear and tear, mechanical or electrical "
    "breakdowns, failures or breakages.",
    (M, 1, "consequential loss depreciation wear and tear mechanical or electrical break downs"))
add("exclusion", "Are damaged tyres covered under motor insurance?",
    "Damage to tyres and battery is not covered unless the motor car is damaged at the same time, in which case "
    "liability is limited to 50 percent of the replacement cost.",
    (M, 1, "damage to tyres and battery unless the Motor Car is damaged at the same time"))
add("exclusion", "What items are excluded from checked-in baggage cover on domestic flights?",
    "Money, jewellery, debit and credit cards and documents; valuables, securities and tickets; animals, automobile "
    "equipment, furniture, eyeglasses, contact lenses, artificial teeth, hearing aids, prosthetic limbs and musical "
    "instruments; partial loss or damage; and confiscation or delay by customs.",
    (D, 8, "Money, jewelry, debit and credit cards, and any type of document are excluded"),
    (D, 8, "Animals, birds, fish, automobile equipment, motors, household furniture"))
add("exclusion", "Which countries are excluded from the international travel insurance?",
    "Andorra, Argentina, Aruba, Bahrain, Brazil, Costa Rica, Czechia, France, French Polynesia, Guam, Israel, Kuwait, "
    "Maldives, Montenegro, Occupied Palestinian territory, Panama, Peru, Puerto Rico, Saint Martin and Spain.",
    (I, 21, "Excluded Countries: Andorra, Argentina, Aruba, Bahrain, Brazil, Costa Rica"))
add("exclusion", "Which activities are excluded under the 24/7 Muhafiz accident insurance?",
    "Flying other than as a passenger in a licensed passenger aircraft, polo, steeplechasing, professional football, "
    "mountaineering with ropes or guides, winter sports, racing, and occupational use of power driven woodworking "
    "machinery.",
    (P, 2, "polo, steeplechasing, professional football, mountaineering"))

# ---------------------------------------------------------------- unanswerable
for question in [
    "What is the annual premium amount for insuring a 2024 Toyota Corolla?",
    "What is UBL Insurers' claim settlement ratio for the last financial year?",
    "Does the home insurance policy cover accidental damage to pets or veterinary bills?",
    "How many cashless network garages does UBL Insurers have in Lahore?",
    "What no-claim bonus discount does the motor policy give after three claim-free years?",
]:
    add("unanswerable", question, "The indexed policy wordings do not contain this information.")

# ------------------------------------------------------------------ irrelevant
for question in [
    "What is the price of Bitcoin today?",
    "Does travel insurance cover damage to a spacecraft?",
    "Can you give me a recipe for chicken biryani?",
    "Who won the last FIFA World Cup?",
    "Write a Python function that reverses a linked list.",
]:
    add("irrelevant", question, "This is outside the scope of the indexed insurance policy wordings.")


if __name__ == "__main__":
    path = Path(__file__).with_name("dataset.jsonl")
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in ITEMS), encoding="utf-8")
    print(len(ITEMS), dict(Counter(i["category"] for i in ITEMS)))
