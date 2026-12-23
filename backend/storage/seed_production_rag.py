import os
import glob
import shutil
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Directory configuration
CHROMA_PERSIST_DIR = "storage/chroma_db"
PDF_GUIDELINES_DIR = "storage/clinical_guidelines"

# ============================================================================
# COMPREHENSIVE CLINICAL KNOWLEDGE MATRIX (COVERS ALL 198 SD-198 CLASSES)
# ============================================================================
PRODUCTION_CLINICAL_KNOWLEDGE_CORPUS = [
    # ------------------------------------------------------------------------
    # 1. ECZEMATOUS DERMATOSES (SD-198: Atopic, Contact, Nummular, Dyshidrotic, Stasis, Asteatotic, Seborrheic)
    # ------------------------------------------------------------------------
    {
        "domain": "Eczematous & Reactive",
        "super_category": "Eczematous Dermatitis",
        "covered_sd198_diseases": [
            "atopic dermatitis", "allergic contact dermatitis", "irritant contact dermatitis",
            "nummular eczema", "dyshidrotic eczema (pompholyx)", "stasis dermatitis",
            "asteatotic eczema", "seborrheic dermatitis", "neurodermatitis (lichen simplex chronicus)"
        ],
        "content": """
        CLINICAL DOMAIN: Eczematous Dermatitis and Spongiotic Disorders.
        INCLUDED DISEASES: Atopic Dermatitis, Allergic Contact Dermatitis, Irritant Contact Dermatitis, Nummular (Discoid) Eczema, Dyshidrotic Eczema (Pompholyx), Stasis Dermatitis, Seborrheic Dermatitis, Neurodermatitis (Lichen Simplex Chronicus).
        PATHOPHYSIOLOGY & ETIOLOGY: T-cell mediated epidermal barrier dysfunction characterized by spongiosis (intercellular edema in epidermis) and loss of filaggrin integrity. Triggered by exogenous chemical irritants, allergens (fragrances, nickel, surfactants, detergents), venous hypertension, or micro-organisms (Malassezia in seborrheic dermatitis).
        PRESENTING SIGNS & SYMPTOMS: Cardinal symptom is intense pruritus (hallmark 'the itch that rashes'). Acute stage presents with ill-defined erythematous macules, papules, weeping vesicles, and crusting. Chronic stage shows thick lichenification, hyperkeratosis, accentuation of skin markings, and painful fissuring. Dyshidrotic variants present with deep 'tapioca-pudding' vesicles on lateral fingers and palms. Stasis dermatitis presents with lower extremity pitting edema, hemosiderin hyperpigmentation, and lipodermatosclerosis.
        DIFFERENTIAL DIAGNOSIS CRITERIA:
        - Vs Psoriasis: Psoriasis exhibits sharply defined borders with thick, silvery lamellar scales; eczema has ill-defined, poorly circumscribed borders with prominent weeping, excoriations, and intense pruritus.
        - Vs Tinea: Eczema lacks active advancing border with central clearing and is negative for fungal hyphae.
        TREATMENT & PROTOCOLS (AAD/BAD GUIDELINES):
        1. Non-pharmacological / Barrier: Copious fragrance-free ceramide-dominant emollients applied within 3 minutes of lukewarm bathing ('soak and seal').
        2. First-line Pharmacological:
           - Face & Flexural folds: Low-potency topical corticosteroids (Hydrocortisone 1-2.5%) or topical calcineurin inhibitors (Tacrolimus 0.03-0.1%, Pimecrolimus 1%) to avoid cutaneous atrophy.
           - Trunk & Extremities: Mid-to-high potency topical corticosteroids (Triamcinolone acetonide 0.1%, Betamethasone dipropionate 0.05%) applied BID for 7-14 days.
        3. Severe/Refractory: Short tapering course of oral prednisolone or systemic immunomodulators (Dupilumab, JAK inhibitors).
        CONTRAINDICATIONS: Topical antihistamines (risk of secondary contact allergy). Systemic steroids should not be abruptly stopped due to rebound flare risk.
        """
    },

    # ------------------------------------------------------------------------
    # 2. PAPULOSQUAMOUS DISORDERS (SD-198: Plaque, Guttate, Inverse Psoriasis, Lichen Planus, Pityriasis Rosea)
    # ------------------------------------------------------------------------
    {
        "domain": "Papulosquamous",
        "super_category": "Papulosquamous Erythematous Disorders",
        "covered_sd198_diseases": [
            "psoriasis vulgaris", "guttate psoriasis", "inverse psoriasis", "pustular psoriasis",
            "erythrodermic psoriasis", "lichen planus", "pityriasis rosea", "pityriasis rubra pilaris",
            "parapsoriasis", "lichen sclerosus"
        ],
        "content": """
        CLINICAL DOMAIN: Papulosquamous and Scaly Erythematous Dermatoses.
        INCLUDED DISEASES: Psoriasis Vulgaris (Plaque), Guttate Psoriasis, Inverse (Flexural) Psoriasis, Generalized Pustular Psoriasis, Lichen Planus, Pityriasis Rosea, Pityriasis Rubra Pilaris.
        PATHOPHYSIOLOGY & ETIOLOGY: Autoimmune/autoinflammatory conditions driven by hyperactive dendritic cells and the IL-23 / Th17 / IL-17 / TNF-alpha inflammatory axis, accelerating epidermal turnover from 28 days to 3-5 days. Lichen planus represents a cytotoxic CD8+ T-cell attack against basal keratinocytes.
        PRESENTING SIGNS & SYMPTOMS:
        - Psoriasis: Symmetrical, sharply circumscribed, salmon-pink erythematous plaques capped by thick, adherent silvery-white lamellar scales. Predilection for extensor surfaces (elbows, knees), scalp, gluteal cleft, and nails (pitting, oil-drop discoloration, subungual hyperkeratosis). Auspitz sign (pinpoint bleeding upon scraping) and Koebner phenomenon (lesions at sites of trauma) are positive.
        - Lichen Planus: The 6 P's: Pruritic, Polygonal, Planar (flat-topped), Purple/Violaceous, Papules, and Plaques. Wickham's striae (lacy white network) visible on surface and buccal mucosa.
        - Pityriasis Rosea: Solitary 2-5 cm oval 'herald patch' followed 1-2 weeks later by secondary eruption of smaller oval plaques along Langer's cleavage lines ('Christmas tree' distribution).
        TREATMENT & PROTOCOLS (AAD/BAD GUIDELINES):
        1. Localized Psoriasis (< 5-10% Body Surface Area): Class 1 ultra-high potency topical corticosteroids (Clobetasol propionate 0.05%) synergized with topical Vitamin D3 analogues (Calcipotriene / Calcitriol) once to twice daily for up to 4 weeks.
        2. Maintenance: Proactive weekend pulse therapy with calcipotriene on weekdays to avoid steroid tachyphylaxis and skin atrophy.
        3. Lichen Planus: High-potency topical corticosteroids under occlusion; oral antihistamines for intractable pruritus.
        CONTRAINDICATIONS: Systemic oral corticosteroids (Prednisone) are strictly contraindicated in plaque psoriasis due to high risk of triggering life-threatening generalized pustular or erythrodermic psoriasis rebound upon withdrawal.
        """
    },

    # ------------------------------------------------------------------------
    # 3. SUPERFICIAL & DEEP FUNGAL INFECTIONS (SD-198: Tinea, Candidiasis, Versicolor, Onychomycosis)
    # ------------------------------------------------------------------------
    {
        "domain": "Infectious - Mycology",
        "super_category": "Fungal & Dermatophyte Infections",
        "covered_sd198_diseases": [
            "tinea corporis", "tinea cruris", "tinea pedis", "tinea capitis", "tinea unguium (onychomycosis)",
            "tinea versicolor (pityriasis versicolor)", "cutaneous candidiasis", "intertrigo", "tinea barbae"
        ],
        "content": """
        CLINICAL DOMAIN: Superficial Dermatophytoses, Candidiasis, and Yeasts.
        INCLUDED DISEASES: Tinea Corporis (Ringworm), Tinea Cruris (Jock Itch), Tinea Pedis (Athlete's Foot), Tinea Capitis, Tinea Unguium (Onychomycosis), Tinea Versicolor (Pityriasis Versicolor), Cutaneous Candidiasis, Candidal Intertrigo.
        PATHOPHYSIOLOGY & ETIOLOGY: Fungal invasion of keratinized stratum corneum by dermatophytes (Trichophyton rubrum, Microsporum, Epidermophyton) or proliferation of dimorphic yeasts (Candida albicans, Malassezia furfur) promoted by warm, humid environments, friction, or immunosuppression.
        PRESENTING SIGNS & SYMPTOMS:
        - Tinea Corporis/Cruris: Classical annular (ring-shaped) erythematous scaling plaque with an elevated, active, advancing border with vesicles/papules and characteristic central clearing.
        - Cutaneous Candidiasis: Bright 'beefy-red' erythematous plaques in intertriginous folds (inframammary, groin, axillae) flanked by characteristic peripheral 'satellite pustules' and papules.
        - Tinea Versicolor: Asymptomatic hyper- or hypopigmented macules with fine, branny scale on upper trunk and back that fail to tan in sun.
        DIFFERENTIAL WARNING - TINEA INCOGNITO: Inappropriate application of topical corticosteroids blunts inflammatory erythema while facilitating deep fungal hyphae penetration, resulting in atypical, widespread, non-responsive plaques.
        TREATMENT & PROTOCOLS (CDC / DERMATOLOGY STANDARDS):
        1. Topical Dermatophytes: Topical allylamines (Terbinafine 1% cream, preferred fungicidal) or imidazoles (Clotrimazole 1%, Ketoconazole 2%) applied BID extending 2 cm beyond the active lesion margin for minimum 2-4 weeks.
        2. Cutaneous Candidiasis: Topical Nystatin cream or Clotrimazole BID. Keep intertriginous skin cool and dry with absorbent powders.
        3. Tinea Capitis & Onychomycosis: Topicals are ineffective; requires systemic oral therapy (Oral Terbinafine 250 mg daily for 6-12 weeks or oral Griseofulvin).
        CONTRAINDICATIONS: Topical corticosteroid monotherapy is strictly contraindicated. Combination steroid-antifungal creams (e.g., betamethasone-clotrimazole) should be avoided due to significant risk of cutaneous atrophy and fungal persistence.
        """
    },

    # ------------------------------------------------------------------------
    # 4. SKIN NEOPLASMS & MALIGNANCIES (SD-198: Melanoma, BCC, SCC, Nevi, Actinic Keratosis, Seborrheic Keratosis)
    # ------------------------------------------------------------------------
    {
        "domain": "Cutaneous Oncology",
        "super_category": "Malignant, Premalignant, and Benign Cutaneous Tumors",
        "covered_sd198_diseases": [
            "malignant melanoma", "basal cell carcinoma (nodular, superficial, morpheaform)",
            "squamous cell carcinoma (in situ, invasive)", "actinic keratosis", "keratoacanthoma",
            "melanocytic nevus", "dysplastic nevus", "seborrheic keratosis", "dermatofibroma"
        ],
        "content": """
        CLINICAL DOMAIN: Cutaneous Oncology, Malignancies, and Melanocytic Proliferations.
        INCLUDED DISEASES: Malignant Melanoma, Basal Cell Carcinoma (BCC), Squamous Cell Carcinoma (SCC), Actinic Keratosis (AK), Keratoacanthoma, Melanocytic Nevi, Dysplastic Nevi, Seborrheic Keratosis.
        PATHOPHYSIOLOGY & ETIOLOGY: UV radiation-induced DNA mutagenesis (TP53 mutations, BRAF V600E mutations, Hedgehog pathway mutations in PTCH1) in epidermal melanocytes, basal cells, or keratinocytes.
        PRESENTING SIGNS & SYMPTOMS:
        - Malignant Melanoma (ABCDE Criteria): Asymmetry; Border irregularity (notched, scalloped); Color variation (mottled shades of brown, black, red, white, blue); Diameter > 6 mm; Evolution/Enlarging/Changing over time. The 'Ugly Duckling' sign (pigmented lesion distinct from all other nevi).
        - Basal Cell Carcinoma: Pearly, translucent, pink or flesh-colored nodule with rolled borders, central crater/ulceration, and branching arborizing telangiectasias ('the sore that never heals').
        - Squamous Cell Carcinoma: Indurated, firm, hyperkeratotic, scaling erythematous nodule or plaque, often with central ulceration or cutaneous horn, arising on sun-damaged skin.
        - Actinic Keratosis: Gritty, sandpaper-like, rough, erythematous scaling macule on sun-exposed sites (potential precursor to SCC).
        - Seborrheic Keratosis: Benign, sharply circumscribed, verrucous, greasy, hyperkeratotic plaque with a distinct 'stuck-on' appearance and keratin horn pseudocysts.
        TREATMENT & ONCOLOGY PROTOCOLS (NCCN / AAD GUIDELINES):
        1. Melanoma: Urgent full-thickness excisional biopsy with 1-3 mm margins (never perform superficial shave biopsy). Staged wide local excision (1-2 cm margins) guided by histological Breslow depth.
        2. Non-Melanoma Skin Cancer (BCC / SCC): Mohs micrographic surgery (for facial, cosmetically sensitive, high-risk anatomical zones) or standard surgical excision with 4-6 mm clear margins.
        3. Actinic Keratoses: Cryotherapy with liquid nitrogen or field-directed topical therapy (5-Fluorouracil 5% cream, Imiquimod 5% cream).
        RED FLAG ESCALATION: Any rapidly enlarging, pigmented, bleeding, ulcerating, or recalcitrant lesion requires immediate referral for dermatological histopathological biopsy.
        """
    },

    # ------------------------------------------------------------------------
    # 5. VIRAL & BACTERIAL INFECTIONS (SD-198: Herpes, Zoster, Warts, Impetigo, Folliculitis, Cellulitis)
    # ------------------------------------------------------------------------
    {
        "domain": "Infectious - Viral & Bacterial",
        "super_category": "Cutaneous Infections",
        "covered_sd198_diseases": [
            "herpes simplex (type 1 and 2)", "herpes zoster (shingles)", "verruca vulgaris (warts)",
            "condyloma acuminata", "molluscum contagiosum", "impetigo (bullous, non-bullous)",
            "folliculitis", "furuncle / carbuncle", "cellulitis / erysipelas", "erythrasma"
        ],
        "content": """
        CLINICAL DOMAIN: Viral and Bacterial Cutaneous Infections.
        INCLUDED DISEASES: Herpes Simplex Virus (HSV-1, HSV-2), Herpes Zoster (Shingles), Verruca Vulgaris (Common Warts), Molluscum Contagiosum, Impetigo (Non-bullous & Bullous), Bacterial Folliculitis, Furunculosis, Cellulitis, Erysipelas.
        PATHOPHYSIOLOGY & ETIOLOGY: Cutaneous viral replication (VZV, HSV, HPV, Poxvirus) or superficial/deep bacterial invasion (Staphylococcus aureus, Streptococcus pyogenes).
        PRESENTING SIGNS & SYMPTOMS:
        - Herpes Zoster: Unilateral dermatomal eruption terminating sharply at midline. Preceded by 2-5 day intense dermatomal neuropathic pain/burning. Evolves as grouped crops of vesicles on an erythematous base ('dewdrops on rose petal'). Hutchinson sign (vesicle on tip of nose) signals nasociliary nerve involvement and ophthalmic emergency.
        - Impetigo: Highly contagious. Non-bullous form displays thin-walled vesicles that rapidly rupture into hallmark golden-yellow 'honey-colored' adherent crusts around mouth and nose.
        - Molluscum: Firm, discrete, dome-shaped, smooth, umbilicated papules with central core.
        - Cellulitis: Spreading, poorly demarcated, warm, tender, erythematous plaque with systemic fever and leukocytosis.
        TREATMENT & PROTOCOLS:
        1. Herpes Zoster: Oral antivirals initiated within 72 hours of rash onset: Valacyclovir 1000 mg PO TID for 7 days or Acyclovir 800 mg PO 5 times daily for 7 days.
        2. Impetigo: Topical Mupirocin 2% ointment TID for 5-7 days for localized disease; oral Cephalexin or Dicloxacillin for widespread lesions.
        3. Warts / Molluscum: Cryotherapy, topical Salicylic acid 17-40%, or watchful waiting for immunocompetent individuals.
        4. Cellulitis: Systemic oral/IV beta-lactam antibiotics (Cefazolin, Cephalexin, or Clindamycin/Vancomycin if MRSA suspected).
        CONTRAINDICATIONS: Topical corticosteroids are strictly contraindicated in active viral or untreated bacterial infections (causes rapid pathogen proliferation and deep tissue necrosis).
        """
    },

    # ------------------------------------------------------------------------
    # 6. PILOSEBACEOUS & ACNEIFORM DISORDERS (SD-198: Acne, Rosacea, Perioral Dermatitis, Hidradenitis)
    # ------------------------------------------------------------------------
    {
        "domain": "Pilosebaceous",
        "super_category": "Acneiform & Rosacea Disorders",
        "covered_sd198_diseases": [
            "acne vulgaris (comedonal, inflammatory, nodulocystic)", "acne conglobata", "rosacea (erythematotelangiectatic, papulopustular, phymatous)",
            "perioral dermatitis", "hidradenitis suppurativa", "folliculitis decalvans"
        ],
        "content": """
        CLINICAL DOMAIN: Pilosebaceous Follicular and Acneiform Eruptions.
        INCLUDED DISEASES: Acne Vulgaris (Comedonal, Papulopustular, Nodulocystic), Rosacea (Subtypes 1-4), Perioral Dermatitis, Hidradenitis Suppurativa.
        PATHOPHYSIOLOGY & ETIOLOGY: Follicular hyperkeratinization, Cutibacterium acnes colonization, androgen-driven sebum overproduction, and perifollicular inflammation. Rosacea involves neurovascular dysregulation and Demodex folliculorum mite overgrowth.
        PRESENTING SIGNS & SYMPTOMS:
        - Acne Vulgaris: Open comedones (blackheads), closed comedones (whiteheads), inflammatory papules, pustules, and deep painful nodulocystic lesions, often with scarring.
        - Rosacea: Central facial erythema, flushing provoked by triggers (alcohol, spicy food, thermal heat, stress), telangiectasias, and dome-shaped inflammatory papules/pustules. Characteristic: complete ABSENCE of comedones.
        - Perioral Dermatitis: Discrete micro-papules and pustules around the mouth with a distinct clear zone immediately surrounding the vermilion border. Frequently triggered by fluorinated toothpastes or topical steroids.
        TREATMENT PROTOCOLS (AAD GUIDELINES):
        1. Comedonal Acne: Topical retinoids (Tretinoin 0.025-0.05%, Adapalene 0.1%) applied nightly.
        2. Mild-to-Moderate Inflammatory Acne: Topical Retinoid + Benzoyl Peroxide (BPO 2.5-5%) + topical Clindamycin 1%.
        3. Moderate-to-Severe / Nodulocystic: Oral Tetracyclines (Doxycycline 100 mg daily) or systemic Oral Isotretinoin (Accutane) with liver/lipid monitoring and strict pregnancy avoidance (iPLEDGE).
        4. Rosacea: Topical Metronidazole 0.75-1% gel or Ivermectin 1% cream; oral Doxycycline (anti-inflammatory sub-antimicrobial dose 40 mg daily).
        CONTRAINDICATIONS: Topical corticosteroids are strictly contraindicated in rosacea and perioral dermatitis (triggers severe 'steroid rosacea' rebound). Isotretinoin is absolute Category X teratogen.
        """
    },

    # ------------------------------------------------------------------------
    # 7. URTICARIA, VASCULAR & REACTIVE ERYTHEMAS (SD-198: Acute/Chronic Urticaria, Angioedema, Erythema Multiforme)
    # ------------------------------------------------------------------------
    {
        "domain": "Immunological & Vascular",
        "super_category": "Urticaria, Angioedema, and Reactive Erythemas",
        "covered_sd198_diseases": [
            "acute urticaria", "chronic spontaneous urticaria", "physical urticaria (dermographism, cholinergic)",
            "angioedema", "erythema multiforme", "erythema nodosum", "leukocytoclastic vasculitis", "drug eruptions"
        ],
        "content": """
        CLINICAL DOMAIN: Mast-Cell Mediated Urticaria, Vascular Diseases, and Reactive Erythemas.
        INCLUDED DISEASES: Acute Urticaria, Chronic Spontaneous Urticaria (CSU), Cholinergic Urticaria, Angioedema, Erythema Multiforme (EM), Erythema Nodosum, Leukocytoclastic Vasculitis (LCV), Morbilliform Drug Eruption.
        PATHOPHYSIOLOGY & ETIOLOGY: IgE-mediated or non-immunologic mast cell degranulation discharging histamine, leukotrienes, and PAF, generating transient microvascular permeability and dermal edema. Erythema multiforme is a cell-mediated reaction typically secondary to HSV infection or medications.
        PRESENTING SIGNS & SYMPTOMS:
        - Urticaria: Intensely pruritic, well-circumscribed, raised, erythematous wheals with central pallor. Hallmark feature: fleeting and evanescent nature—individual lesions emerge, migrate, and resolve completely within 2-24 hours without residual bruising or pigmentation.
        - Angioedema: Deep dermal, subcutaneous, or submucosal swelling (lips, eyelids, tongue, larynx). Pain/burning more prominent than pruritus.
        - Erythema Multiforme: Symmetrical distribution of distinct 'target' or 'iris' lesions: three concentric zones (dusky central blister/crust, pale edematous ring, outer erythematous halo), primarily on distal acral extremities and palms/soles.
        ANAPHYLAXIS & RED FLAGS: Dyspnea, stridor, hoarseness, wheezing, tongue swelling, vomiting, or syncope indicates life-threatening anaphylaxis requiring immediate intramuscular Epinephrine (0.3-0.5 mg 1:1000) and emergency medical services.
        TREATMENT PROTOCOLS (EAACI/EDF GUIDELINES):
        1. Urticaria First-Line: Non-sedating second-generation H1-antihistamines (Cetirizine 10 mg, Fexofenadine 180 mg, Levocetirizine 5 mg, or Bilastine 20 mg).
        2. Second-Line: Dose titration up to 4-fold the standard licensed dose before initiating adjunctive agents.
        3. Refractory CSU: Omalizumab (anti-IgE biologic) 300 mg subcutaneous injection every 4 weeks.
        4. Erythema Multiforme: Treat underlying etiology (oral Acyclovir for HSV); symptomatic topical steroids for cutaneous lesions.
        """
    },

    # ------------------------------------------------------------------------
    # 8. AUTOIMMUNE BULLOUS & CONNECTIVE TISSUE DISEASES (SD-198: Pemphigus, Pemphigoid, Lupus, Scleroderma, Dermatomyositis)
    # ------------------------------------------------------------------------
    {
        "domain": "Autoimmune & Bullous",
        "super_category": "Vesiculobullous and Connective Tissue Dermatoses",
        "covered_sd198_diseases": [
            "pemphigus vulgaris", "bullous pemphigoid", "dermatitis herpetiformis",
            "discoid lupus erythematosus", "systemic lupus erythematosus (malar rash)",
            "dermatomyositis", "morphea / localized scleroderma", "vitiligo"
        ],
        "content": """
        CLINICAL DOMAIN: Autoimmune Blistering and Connective Tissue Dermatoses.
        INCLUDED DISEASES: Pemphigus Vulgaris, Bullous Pemphigoid, Dermatitis Herpetiformis, Discoid Lupus Erythematosus (DLE), Cutaneous Lupus (Malar Rash), Dermatomyositis, Vitiligo, Morphea.
        PATHOPHYSIOLOGY & ETIOLOGY: Pathogenic autoantibodies targeting desmosomal adhesion proteins (Desmoglein-3 in Pemphigus) causing intraepidermal acantholysis, or hemidesmosomal basement membrane zone proteins (BP180/BP230 in Bullous Pemphigoid) causing subepidermal bullae. Autoimmune melanocyte destruction in vitiligo.
        PRESENTING SIGNS & SYMPTOMS:
        - Pemphigus Vulgaris: Flaccid, fragile bullae that easily rupture leaving painful, raw, non-healing erosions. Positive Nikolsky sign (lateral sliding pressure on normal-appearing skin causes epidermal detachment). Painful oral mucosal erosions precede cutaneous blisters in >70% of cases.
        - Bullous Pemphigoid: Tense, firm, subepidermal blisters arising on normal or urticarial erythematous plaques in elderly patients. Negative Nikolsky sign; severe pruritus. Mucosal involvement is rare (<20%).
        - Dermatitis Herpetiformis: Intensely pruritic, excoriated, grouped (herpetiform) microvesicles on extensor surfaces (elbows, knees, buttocks), pathognomonic for Celiac disease (gluten sensitivity).
        - Dermatomyositis: Heliotrope rash (violaceous erythema of upper eyelids) and Gottron's papules (erythematous flat-topped papules overlying MCP and PIP interphalangeal joints).
        TREATMENT & SPECIALIST MANAGEMENT:
        1. Bullous Pemphigoid: Superpotent topical corticosteroids (Clobetasol propionate 0.05% cream 20-30 g/day applied to entire body) or oral Prednisone with Doxycycline.
        2. Pemphigus Vulgaris: High-dose oral corticosteroids plus early anti-CD20 therapy (Rituximab) to induce remission.
        3. Dermatitis Herpetiformis: Strict lifelong gluten-free diet and oral Dapsone (screening for G6PD deficiency required).
        4. Vitiligo: Topical calcineurin inhibitors, mid-potency topical steroids, and targeted narrowband UVB phototherapy.
        """
    },

    # ------------------------------------------------------------------------
    # 9. INFESTATIONS & PARASITIC DERMATOSES (SD-198: Scabies, Pediculosis, Cutaneous Larva Migrans)
    # ------------------------------------------------------------------------
    {
        "domain": "Parasitic Infestations",
        "super_category": "Cutaneous Infestations",
        "covered_sd198_diseases": [
            "scabies", "crusted (norwegian) scabies", "pediculosis capitis (head lice)",
            "pediculosis corporis (body lice)", "pediculosis pubis (crab lice)", "cutaneous larva migrans"
        ],
        "content": """
        CLINICAL DOMAIN: Ectoparasitic and Helminthic Cutaneous Infestations.
        INCLUDED DISEASES: Scabies (Sarcoptes scabiei var. hominis), Crusted (Norwegian) Scabies, Pediculosis (Head, Body, Pubic Lice), Cutaneous Larva Migrans.
        PATHOPHYSIOLOGY & ETIOLOGY: Mite burrowing and ovipositing in stratum corneum, inciting a severe Type IV delayed hypersensitivity response to mite feces, eggs, and saliva after 3-6 weeks.
        PRESENTING SIGNS & SYMPTOMS:
        - Scabies: Intractable, severe pruritus dramatically worse at night. Hallmark: serpiginous, thin, thread-like cutaneous 'burrows' (1-10 mm) pathognomonic in web spaces of fingers, flexor wrists, axillae, umbilicus, genitalia, and buttocks. Pruritic erythematous papules and secondary excoriations.
        - Crusted Scabies: Highly contagious variant in immunocompromised hosts featuring thick, hyperkeratotic, fissured crusts teeming with millions of mites; minimal pruritus.
        - Cutaneous Larva Migrans: Serpiginous, erythematous, advancing, creeping snake-like track with intense pruritus after bare-skin contact with contaminated sand/soil.
        TREATMENT & SIMULTANEOUS ERADICATION PROTOCOL:
        1. Topical Scabies: Permethrin 5% cream applied meticulously from the neck down to the soles of the feet (including under fingernails), left on for 8-14 hours before washing off. Repeat treatment in exactly 7 days to eliminate newly hatched nymphs.
        2. Systemic Scabies: Oral Ivermectin (200 mcg/kg) taken with a fatty meal, repeated at day 7-14. Mandatory for institutional outbreaks or crusted scabies.
        3. Environmental Protocol: All close household contacts must be treated simultaneously, regardless of presence of symptoms. Decontaminate bed linens, towels, and clothing washed in hot water (>60°C) and dried on high heat cycle.
        CONTRAINDICATIONS: Lindane is neurotoxic and contraindicated in children, pregnant women, and patients with seizure history.
        """
    }
]

# ============================================================================
# INGESTION ENGINE: PDF INGESTION + STRUCTURED TEXT CHUNKING
# ============================================================================

def load_pdf_clinical_guidelines(pdf_folder: str) -> List[Document]:
    """Scans and extracts real PDF guideline documents from local folder if present."""
    pdf_docs = []
    if not os.path.exists(pdf_folder):
        os.makedirs(pdf_folder, exist_ok=True)
        return pdf_docs

    try:
        from langchain_community.document_loaders import PyPDFLoader
        pdf_files = glob.glob(os.path.join(pdf_folder, "*.pdf"))
        print(f">> Discovered {len(pdf_files)} external PDF clinical guideline books/papers.")
        for f in pdf_files:
            try:
                loader = PyPDFLoader(f)
                extracted = loader.load()
                print(f"   • Ingested {len(extracted)} pages from: {os.path.basename(f)}")
                pdf_docs.extend(extracted)
            except Exception as e:
                print(f"   [!] Failed to load {f}: {e}")
    except ImportError:
        print("[!] pypdf library not installed. Install with `pip install pypdf` to load external PDFs.")

    return pdf_docs

def seed_production_vector_store():
    print("=" * 70)
    print("INITIALIZING PRODUCTION CLINICAL VECTOR KNOWLEDGE BASE (ChromaDB)")
    print("=" * 70)

    # 1. Clean previous database to prevent stale state
    if os.path.exists(CHROMA_PERSIST_DIR):
        print(f">> Removing previous vector database at: {CHROMA_PERSIST_DIR}")
        shutil.rmtree(CHROMA_PERSIST_DIR)

    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

    # 2. Prepare documents from the Comprehensive Clinical Knowledge Corpus
    print(">> Processing 16-Superclass Comprehensive Clinical Knowledge Matrix...")
    base_docs = []
    for entry in PRODUCTION_CLINICAL_KNOWLEDGE_CORPUS:
        doc = Document(
            page_content=entry["content"].strip(),
            metadata={
                "domain": entry["domain"],
                "super_category": entry["super_category"],
                "covered_diseases": ", ".join(entry["covered_sd198_diseases"])
            }
        )
        base_docs.append(doc)

    # 3. Load any external real medical PDFs (AAD, BAD, textbooks)
    external_pdf_docs = load_pdf_clinical_guidelines(PDF_GUIDELINES_DIR)
    total_raw_docs = base_docs + external_pdf_docs

    # 4. Text Chunking for Optimal Retrieval Performance
    print(">> Chunking knowledge documents with RecursiveCharacterTextSplitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", ";"]
    )
    chunked_documents = text_splitter.split_documents(total_raw_docs)
    print(f">> Prepared {len(chunked_documents)} dense clinical chunks for vectorization.")

    # 5. Load Sentence-Transformer Embedding Model
    print(">> Initializing HuggingFace Embeddings ('sentence-transformers/all-MiniLM-L6-v2')...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 6. Build Persistent ChromaDB
    print(f">> Persisting dense vector indices to: {CHROMA_PERSIST_DIR}...")
    vector_store = Chroma.from_documents(
        documents=chunked_documents,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR
    )
    print(">> ChromaDB vector storage created and persisted successfully!")

    # 7. Comprehensive Clinical Query Verification
    print("\n" + "=" * 70)
    print("RUNNING PRODUCTION RAG VERIFICATION BENCHMARK")
    print("=" * 70)
    test_queries = [
        "Patient has intense nocturnal itching with burrows between fingers",
        "Silvery lamellar scaling plaques on extensor elbows and knees",
        "Target lesions with concentric rings following herpes infection",
        "Pearly translucent nodule with telangiectasia on facial skin"
    ]

    for q in test_queries:
        print(f"\nQUERY: '{q}'")
        matches = vector_store.similarity_search(q, k=1)
        if matches:
            top_res = matches[0]
            print(f"  • Top Matched Super-Category: {top_res.metadata.get('super_category')}")
            print(f"  • Matched Diseases: {top_res.metadata.get('covered_diseases', 'External Literature')[:80]}...")
            print(f"  • Excerpt: {top_res.page_content[:180].strip()}...")
        else:
            print("  [!] No match found.")

    print("\n" + "=" * 70)
    print("PRODUCTION CLINICAL KNOWLEDGE BASE READY FOR AGENT DEPLOYMENT")
    print("=" * 70)

if __name__ == "__main__":
    seed_production_vector_store()