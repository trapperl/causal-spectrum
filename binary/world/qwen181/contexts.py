"""Fixed public synthetic histories for the 181 quick check."""
import numpy as np

from ..qwen177 import tapes
from ..qwen180 import contexts as earlier

# Begin after four tokens. Use varied vocabulary because the very first QKV
# projection sees only the current token's embedding, irrespective of history.
FIRST = 3
DISCOVERY = (
    # Outdoors
    "Ancient forests shelter wild deer beneath tall pine branches where soft green moss covers fallen logs along narrow paths through early fog",
    "Slow rivers carry fine brown sand past quiet fields until wide bends expose fresh clay banks beside empty fishing villages",
    "Winter storms push heavy snow across mountain passes while bright search lights mark safe routes toward warm cabins below the ridge",
    "Desert travelers follow faint camel tracks between steep red dunes before rising winds erase every trace beneath the burning sun",
    "Coastal cliffs hide deep caves where hungry seals find temporary shelter from violent waves striking sharp black rocks at high tide",
    "Spring floods leave shallow pools among river stones and tiny silver fish race through tangled roots seeking cooler shaded water",
    "Yellow flowers attract busy bees whose wings scatter golden dust over smooth leaves near the edge of an abandoned farm",
    "Huge birds circle distant peaks above broken ice while clouds cast dark shadows across frozen lakes and silent northern valleys",
    # Everyday scenes
    "Weekend markets fill crowded streets with warm bread and sweet fruit as loud vendors offer local cheese beside colorful wooden carts",
    "Morning traffic moves slowly around parked trucks while tired drivers wait behind school buses and watch delivery bikes cross busy lanes",
    "Public gardens host free outdoor concerts during summer evenings when families bring folding chairs and share cold drinks under paper lights",
    "Small children build strange castles using kitchen boxes then draw secret windows and paint tiny doors with leftover blue ink",
    "Night workers clean bright glass offices before security guards lock empty meeting rooms and check every entrance along the ground floor",
    "Fresh coffee smells stronger inside small shops where friendly staff grind roasted beans before serving thick cream in large white cups",
    "Saturday shoppers browse vintage jackets and dress shirts beside polished boots while teenage friends compare prices on matching leather bags",
    "Street artists sketch quick portraits using rough charcoal lines against plain grey sheets then add careful details around expressive eyes",
    # Arts and crafts
    "Classical dancers balance graceful turns with sudden jumps while stage lights slowly fade and a single drum signals the final scene",
    "Modern painters mix rich purple tones with pale pink highlights to capture fleeting reflections on the surface of still harbor water",
    "Detailed pencil drawings reveal hidden patterns across delicate insect wings and show curved joints connecting thin legs to unusually large bodies",
    "Local craftsmen shape solid oak boards into round dining tables before applying clear oil to protect natural grain from wet plates",
    "Handmade quilts combine square cotton patches with bright silk strips arranged in diagonal bands around a central flower design for warmth",
    "Film editors cut long dialogue scenes into short dramatic exchanges while keeping background action consistent across changing camera angles and locations",
    "Museum staff display rare coins beside original letters written by famous explorers who mapped remote islands during dangerous sea voyages",
    "Young musicians practice simple scales on brass instruments before playing complex jazz pieces together in the main hall after lunch",
    # Science
    "Light waves bend slightly upon entering clear water because speed depends on the material through which energy travels during each experiment",
    "Electric current creates magnetic fields around copper wires and changing the direction of charge flow reverses the resulting compass needle movement",
    "Powerful telescopes collect faint signals from distant galaxies allowing astronomers to study unusual objects beyond our own solar system at night",
    "Ocean currents transport heat between tropical waters and colder regions influencing global weather patterns along both eastern and western shores",
    "Plant roots absorb essential minerals from surrounding soil while broad leaves convert sunlight into stored energy through a chemical reaction",
    "Volcanic eruptions release hot gas and clouds of ash that settle across nearby farmland long after molten rock cools completely",
    "Bird migration routes shift over several decades as climate conditions change and familiar feeding grounds become less reliable during dry seasons",
    "Sound travels through solid metal faster than through warm air so railway tracks can transmit vibrations before approaching trains become visible",
    # Engineering
    "Bridge designers distribute traffic loads across steel beams supported by concrete towers with flexible joints allowing gradual expansion during hot days",
    "Aircraft wings generate lift through pressure differences while pilots adjust control surfaces to maintain stable flight under changing wind conditions",
    "Solar panels convert direct sunlight into electrical power which battery packs store until household demand increases during the evening rush",
    "Factory robots assemble compact engines using precise movements guided by optical sensors that detect missing parts before final quality inspection",
    "Water pumps move liquid uphill through sealed pipes while automatic valves prevent reverse flow whenever the main motor stops running",
    "Railway engineers inspect wheel bearings and brake pads during routine maintenance visits before passenger coaches return to regular regional service",
    "Tunnel construction crews drill test holes through hard stone to locate unstable sections before bringing larger machines beneath occupied buildings",
    "Wireless towers exchange digital messages across radio channels while network equipment selects available frequencies to reduce interference between neighboring stations",
    # Food
    "Roast sliced carrots with olive oil and crushed garlic until tender edges turn slightly brown then sprinkle fresh herbs across the tray",
    "Beat softened butter with sugar until smooth before adding eggs and folding sifted flour gently into the pale yellow mixture",
    "Combine cooked rice with chopped onions and green peppers then stir through tomato sauce before serving beside grilled chicken breasts",
    "Toast whole spices over low heat until fragrant then crush seeds into coarse powder and mix with plain yogurt for dinner",
    "Fresh apple juice tastes sharper after adding lemon slices while crushed ice and mint leaves make a refreshing summer drink",
    "Steam fish gently above boiling water with ginger strips and spring onions before pouring warm sesame oil across the finished dish",
    "Slice ripe pears into thin pieces and arrange overlapping layers inside a shallow pastry shell filled with sweet almond cream",
    "Simmer potatoes in vegetable stock until nearly soft then add frozen peas and blend carefully into thick soup for lunch",
    # Sport
    "Professional runners alternate fast training sessions with gentle recovery walks while coaches monitor weekly distance and adjust target speeds before races",
    "Football fans cheer loudly when visiting players miss easy chances near goal and home defenders regain possession before the referee calls time",
    "Tennis courts need regular surface repairs because repeated movement along the baseline wears down painted lines and leaves uneven patches near corners",
    "Baseball teams rotate starting pitchers throughout busy tournament weeks while keeping experienced players available for close games against stronger opponents",
    "Basketball practice begins with passing drills followed by shooting exercises where each player collects missed attempts and quickly returns the ball",
    "Competitive swimmers complete repeated laps using different strokes to improve breathing rhythm and build strength before upcoming championship events next month",
    "Rock climbing requires careful foot placement and controlled weight shifts while experienced partners manage ropes from secure positions below difficult routes",
    "Cyclists wear bright helmets and reflective clothing during evening rides along shaded roads where turning vehicles sometimes block narrow bike lanes",
    # Civic life
    "City councils debate proposed changes to building rules while residents request better access to public parks and affordable housing near transit",
    "Library volunteers sort donated books into fiction and history sections before attaching colored labels that help younger readers locate favorite authors",
    "Town planners compare population growth against available classroom space when deciding where new schools should open during the coming decade",
    "Neighborhood groups organize weekly cleanup events and collect plastic waste along busy sidewalks before recycling crews arrive with separate containers",
    "Regional elections bring lively discussion about public transport funding as candidates explain spending priorities during televised debates with independent journalists",
    "Community centers offer language classes and practical workshops where recent arrivals learn useful skills while meeting neighbors from different cultural backgrounds",
    "Historic districts protect traditional buildings through strict renovation guidelines that preserve original window shapes and exterior colors along major shopping streets",
    "Volunteer networks deliver essential supplies to isolated households whenever severe weather interrupts regular bus schedules across rural areas during winter months",
    # Work
    "Project managers assign tasks according to employee strengths and review progress during brief daily meetings ahead of important client presentations",
    "Customer support agents handle incoming requests by recording reported symptoms and asking specific questions before forwarding difficult cases to senior specialists",
    "Small businesses track monthly expenses against expected revenue using shared spreadsheets that highlight unexpected costs and overdue payments from regular clients",
    "Product designers interview potential users before creating simple models that demonstrate practical features without requiring expensive materials or specialized manufacturing tools",
    "Office assistants prepare printed reports and confirm travel arrangements while department heads review budgets for upcoming conferences and annual planning sessions",
    "Warehouse teams scan incoming packages and compare actual quantities with purchase orders before moving approved items onto clearly marked storage shelves",
    "Job applicants describe previous responsibilities and provide concrete examples of successful collaboration while hiring panels assess technical knowledge and communication skills",
    "Freelance writers negotiate publication dates with magazine editors before submitting revised drafts that address reader feedback and correct minor factual errors",
    # Communication
    "Language learners remember unfamiliar vocabulary through short conversations where common phrases appear naturally alongside gestures and clearly illustrated classroom examples",
    "News reports separate confirmed facts from personal opinions by quoting several independent sources and describing events in their proper historical context",
    "Successful speeches begin with memorable opening lines that capture audience attention before introducing supporting evidence and explaining the central argument in detail",
    "Clear instructions list required materials before describing individual steps in logical order and identifying likely mistakes that beginners often make",
    "Written summaries remove repeated information while preserving key conclusions and important exceptions that might otherwise change the meaning of original documents",
    "Translation software handles everyday expressions reasonably well but unusual references and regional dialects still require careful judgement from experienced human reviewers",
    "Formal invitations include precise arrival times and suggested clothing choices so guests can prepare suitable outfits and arrange transport in advance",
    "Radio hosts introduce guest speakers with brief personal stories before inviting listeners to send questions about topics discussed during earlier broadcasts",
    # Mathematics
    "Parallel lines drawn across opposite sides of a rectangle form equal right angles while diagonal segments have exactly the same length",
    "Prime numbers greater than two must be odd because every larger even integer already has at least three positive divisors",
    "Multiplying both sides of an inequality by a negative quantity reverses the comparison sign and preserves the original solution set",
    "Random selections made without replacement gradually reduce the pool of remaining options and may alter probabilities for later draws from the bag",
    "Plotting independent observations along horizontal and vertical axes reveals possible relationships between measured variables including clusters and obvious extreme values",
    "Geometric sequences grow by repeating a constant multiplication while arithmetic sequences advance through equal additions starting from the initial term",
    "Sorting numerical values from smallest to largest makes finding the median straightforward even when extreme observations greatly affect the sample mean",
    "Adding fractions with different denominators requires expressing both quantities using equivalent units before combining their numerators into a single total",
    # Programming, mathematical notation and data
    "def normalize_title(text):\n    words = text.strip().split()\n    return ' '.join(part.capitalize() for part in words)",
    "SELECT category, COUNT(*) AS total FROM products WHERE available = TRUE GROUP BY category ORDER BY total DESC LIMIT 10",
    "const finished = tasks.filter(item => item.done).map(item => item.title);\nconsole.log(finished.join(', '));",
    "for index, value in enumerate(samples):\n    if value > threshold:\n        selected.append((index, value))",
    "struct Point { double x; double y; };\ndouble area(Point a, Point b) { return a.x * b.y - a.y * b.x; }",
    "let squares: Vec<i32> = (1..=12).map(|number| number * number).collect();\nassert_eq!(squares[0], 1);",
    "Solve x² + 7x + 12 = 0 by factoring the quadratic expression into two linear terms with integer coefficients.",
    "Coordinates (3, -2) and (7, 1) give a horizontal change of four and a vertical change of three, so the distance equals five.",
    # Natural history
    "Humpback whales communicate across vast distances using complex songs composed of repeated sounds that gradually evolve throughout each breeding season",
    "Wild elephants gather beneath scattered trees during extreme midday heat while younger calves splash together in muddy ponds beside older relatives",
    "Coral reefs support diverse marine communities including colorful shrimp and small tropical fish that hide inside narrow gaps between branching structures",
    "Desert foxes avoid intense sunlight by sleeping underground during daylight hours before emerging to hunt small rodents under cooler evening skies",
    "Garden spiders repair damaged webs each morning by spinning fresh threads across wider gaps between nearby shrubs and sturdy fence posts",
    "Mountain goats climb nearly vertical slopes using specially shaped feet that grip uneven surfaces and maintain balance along exposed rocky ledges",
    "Arctic animals survive freezing temperatures through thick insulating fur and seasonal feeding habits that help maintain adequate energy reserves during winter",
    "Honey production depends on healthy colonies finding abundant flowering plants within reasonable flying distance throughout spring and early summer months",
    # Places and travel
    "International airports direct arriving passengers toward separate baggage collection areas where electronic displays indicate the correct belt for each scheduled flight",
    "Overnight ferries connect remote coastal communities with mainland ports while carrying commercial vehicles and delivering fresh supplies to island stores",
    "Mountain resorts attract skiing enthusiasts during colder months before reopening hiking trails and offering guided nature walks throughout the warmer season",
    "Central squares feature decorative fountains surrounded by outdoor restaurants where curious tourists study folded maps and plan visits to nearby landmarks",
    "Historic castles overlook peaceful villages with narrow stone alleys winding between family homes and traditional bakeries selling regional specialties to visitors",
    "Underground stations display detailed network maps showing transfer points and accessible exits near major attractions throughout the crowded capital district",
    "Rental agencies provide road maps and vehicle manuals explaining dashboard controls before travelers begin unfamiliar journeys through neighboring countries by car",
    "Budget hotels include basic breakfast service and shared laundry facilities while offering secure luggage storage after guests leave their rooms at checkout",
    # Technology
    "Computer memory stores temporary data needed by running applications while permanent files remain available through separate drives after the machine shuts down",
    "Image compression algorithms represent neighboring pixels efficiently when similar colors occupy broad regions with few sharp boundaries or fine texture details",
    "Mobile devices reduce energy consumption by lowering screen brightness and limiting background updates whenever battery levels fall below preset thresholds",
    "Database tables organize related records into named columns while unique keys distinguish individual entries even when several descriptive fields match exactly",
    "Web browsers render structured documents using layout rules that adapt page elements to different display sizes and preferred reading settings",
    "Search engines rank relevant results according to query terms and document content while accounting for spelling variations and alternate word forms",
    "Machine learning systems estimate unknown relationships from training examples and evaluate predictions against separate samples drawn from previously unseen observations",
    "Programming languages define precise syntax rules that distinguish valid expressions from accidental mistakes such as missing brackets or unmatched quotation marks",
    # Short fiction
    "Grandmother kept thirteen keys inside a velvet purse yet none could open the mysterious cabinet hidden behind her bedroom mirror",
    "Captain Harris noticed fresh footprints crossing the dusty deck although every sailor had spent the entire afternoon repairing nets below",
    "Midnight brought an unexpected visitor wearing a bright orange coat and carrying a tiny cage filled with perfectly folded paper cranes",
    "Someone had replaced every portrait in the upstairs gallery with paintings of empty rooms seen from exactly the same strange angle",
    "Julian found a sealed envelope among yesterday's newspapers and recognized the faded handwriting of a friend who disappeared many years earlier",
    "Nobody remembered planting roses beside the old workshop but each September their deep crimson petals covered the entire western wall",
    "Three clocks struck different hours as the young detective entered the abandoned hotel and quietly placed her suitcase beside reception",
    "Maya pulled a copper bell from the bottom drawer and rang it twice before stepping carefully through the newly opened passage",
)

EVALUATION = (
    "Beneath a broken street lamp a stranger waited patiently for the last tram to arrive",
    "Perfectly round bubbles floated past the window while music played softly in the next room",
    "Which changes would improve this paragraph without altering its original meaning or intended tone?",
    "Carefully compare the two electric motors and identify the source of the unusual vibration",
    "Students walking home from practice spotted a rainbow above the distant hills behind their school",
    "Closed curtains kept the room cool throughout the long afternoon despite the unusually hot weather",
    "Without opening either box determine which one contains the heavier object using only a balance",
    "An empty bottle drifted toward the pier with a rolled note visible through the glass",
    "Subtract twice the smaller integer from the larger one and divide the difference by four",
    "Thirty blue marbles and ten white marbles are mixed thoroughly inside a cloth bag",
    "Draw two circles that touch at exactly one point and connect their centers with a straight line",
    "Average speed equals the total distance covered divided by the time taken to complete the journey",
    "Freshly cut grass covered the playground after yesterday's game ended just before sunset",
    "Original manuscripts sometimes contain notes in the margins that explain why passages were removed",
    "Careful observation of the moon over several weeks reveals a regular sequence of changing shapes",
    "Larger containers often require extra support when stacked together on narrow shelves above the floor",
    "Reverse the order of words in a list without changing the spelling of individual entries",
    "while queue:\n    node = queue.pop()\n    visited.add(node)\n    queue.extend(neighbors[node] - visited)",
    "function double(n) { return n * 2; }\nconsole.log(double(6));",
    "scores = [8, 5, 9, 2]\nmaximum = max(scores)\nprint(maximum)",
    "Fresh vegetables should be washed and dried before placing them in the lower drawer",
    "Nobody could remember the name of the tiny restaurant opposite the station on that rainy evening",
    "Dense fog prevented the rescue team from locating the missing boat until late the following morning",
    "Instead of throwing away the broken chair we decided to repair its damaged wooden frame",
    "Thomas bought a return ticket and hurried across the crowded platform toward the open train doors",
    "Paper airplanes fly farther when the wings are balanced and the folds are straight",
    "Annual rainfall varies considerably across the region because mountains block winds arriving from the coast",
    "Open spaces between buildings allow daylight to reach apartments on the lower floors",
    "Handwritten recipes collected from several generations filled an entire drawer in the kitchen",
    "During rehearsal the youngest actor forgot his first line and immediately began laughing",
    "Where should the new crossing be placed to reduce delays for people walking to work?",
    "Nobody expected the package to arrive before the end of the month so early delivery was a surprise",
)

# Reserved for a future check. Compare only initial prefixes to protect the split.
RESERVED = (
    "Curtains rose slowly above the crowded ballroom as the musicians prepared to begin",
    "Floating leaves revealed the direction of the current beneath the wooden bridge",
    "Weekly forecasts suggest warmer temperatures will return to the valley after several days of rain",
    "Eight identical cubes can be stacked together to form one larger cube with twice the side length",
    "Learning another language often changes the way people notice patterns in familiar speech",
    "Build an index mapping every letter in the string to its first position",
    "Pale blue shadows slowly appeared on the wall when the afternoon sun moved behind the trees",
    "Unfinished sketches covered both sides of the notebook that the artist left behind",
)


def batches(tokenizer):
    """Return discovery inputs and evaluation inputs with one extra label token."""
    start = FIRST + 1

    def encode(texts, length):
        rows = [tokenizer.encode(s, add_special_tokens=False)[:length] for s in texts]
        if any(len(row) != length for row in rows):
            raise ValueError("short 181 context")
        return np.asarray(rows, dtype=np.int64)

    if len(DISCOVERY) != 128 or len(EVALUATION) != 32:
        raise ValueError("wrong 181 split size")
    discovery = encode(DISCOVERY, start+15)
    evaluation = encode(EVALUATION, start+8)
    old = (tapes.STEMS + tapes.UNSEEN + (tapes.GENERATION,) +
           earlier.SUPPORT + earlier.SCREEN + earlier.FRESH)
    # Different first histories imply different histories at all later positions.
    seen = set(map(tuple, encode(old, start)))
    for rows in (discovery, evaluation, encode(RESERVED, start)):
        for prefix in map(tuple, rows[:, :start]):
            if prefix in seen:
                raise ValueError("overlapping 181 context")
            seen.add(prefix)
    return discovery, evaluation
