"""The glossary: short plain-English definitions. Pure data and one filter function (no Streamlit).

Each entry is (term, meaning, group, question to send to the chat). Meanings are deliberately short and
general. They are education, not advice, and slang meanings are marked as informal usage because slang has
no official definitions. The chat gives the longer, sourced version.
"""

GROUPS = ["Basics", "Markets and prices", "Risk", "Retirement and taxes", "Planning", "Slang"]

SLANG_NOTE = "Slang is informal. Meanings shift over time and there is no official definition."

# (term, meaning, group, question for the chat)
TERMS: list[tuple[str, str, str, str]] = [
    # Basics
    ("Stock", "A small piece of ownership in a company.", "Basics", "What is a stock?"),
    ("Bond", "A loan you make to a company or government that pays you interest.", "Basics", "What is a bond?"),
    ("ETF", "A fund you can buy as one share that holds many investments inside it.", "Basics",
     "What is an ETF?"),
    ("Mutual fund", "A pooled fund run by a manager that holds many investments. It is priced once a day.",
     "Basics", "What is a mutual fund?"),
    ("Index fund", "A fund that copies a market index, such as the S&P 500, instead of picking investments.",
     "Basics", "What is an index fund?"),
    ("Dividend", "A payment some companies make to shareholders out of their profits.", "Basics",
     "What is a dividend?"),
    ("Compound growth", "Growth on your earlier growth: gains are added to the balance and then earn gains too.",
     "Basics", "What is compound interest?"),
    # Markets and prices
    ("Market cap", "A company's total stock value: share price times number of shares. It shows company size.",
     "Markets and prices", "What is market cap?"),
    ("P/E ratio", "Share price divided by earnings per share. A common way to compare how the market prices "
     "a company's profits.", "Markets and prices", "What is a P/E ratio?"),
    ("Index", "A list of stocks used to track a market, such as the S&P 500 or the Dow.", "Markets and prices",
     "What is a stock market index?"),
    ("Bull market", "A long period when prices are generally rising.", "Markets and prices",
     "What is a bull market?"),
    ("Bear market", "A long period when prices are generally falling, often described as a drop of 20% or more.",
     "Markets and prices", "What is a bear market?"),
    ("10-K", "A company's yearly report filed with the SEC, with its financial statements and risks.",
     "Markets and prices", "What is a 10-K and how do I read it?"),
    ("Ticker", "The short code for a stock, such as AAPL for Apple.", "Markets and prices",
     "What is a stock ticker?"),
    # Risk
    ("Diversification", "Spreading money across many investments so one bad result hurts less.", "Risk",
     "What is diversification?"),
    ("Volatility", "How much and how fast a price moves up and down.", "Risk", "What is volatility?"),
    ("Risk tolerance", "How much loss you can accept emotionally without panicking.", "Risk",
     "What is risk tolerance?"),
    ("Concentration risk", "Having too much of your money in one investment or one company.", "Risk",
     "What is concentration risk?"),
    ("Inflation", "A general rise in prices over time, so the same money buys less.", "Risk",
     "What is inflation?"),
    ("Time horizon", "How long until you need the money. A longer horizon usually allows more ups and downs.",
     "Risk", "What is a time horizon?"),
    ("Rebalancing", "Adjusting your holdings back to your target mix after prices move.", "Risk",
     "What is rebalancing?"),
    # Retirement and taxes
    ("401(k)", "A retirement account offered by an employer, often with pre-tax contributions.",
     "Retirement and taxes", "What is a 401(k)?"),
    ("IRA", "An individual retirement account you open yourself. Traditional and Roth types are taxed differently.",
     "Retirement and taxes", "What is an IRA?"),
    ("Roth account", "A retirement account funded with after-tax money. Qualified withdrawals can be tax-free.",
     "Retirement and taxes", "What is a Roth IRA?"),
    ("Capital gain", "The profit when you sell an investment for more than you paid.", "Retirement and taxes",
     "How are capital gains taxed?"),
    ("Cost basis", "What you paid for an investment. It is used to work out your gain or loss.",
     "Retirement and taxes", "What is cost basis?"),
    ("Employer match", "Money an employer adds to your retirement account when you contribute.",
     "Retirement and taxes", "What is an employer match?"),
    # Planning
    ("Emergency fund", "Cash set aside for surprises such as job loss or repairs.", "Planning",
     "What is an emergency fund?"),
    ("Net worth", "What you own minus what you owe.", "Planning", "What is net worth?"),
    ("FIRE", "Financial independence, retire early: a movement built around saving and investing a large share "
     "of income.", "Planning", "What does FIRE mean in personal finance?"),
    ("Side hustle", "Extra work or income outside your main job.", "Planning", "What is a side hustle?"),
    # Slang
    ("FOMO", "Fear of missing out: the urge to buy because everyone else seems to be making money.", "Slang",
     "What does FOMO mean in investing?"),
    ("YOLO", "'You only live once': putting a lot into one risky bet. The lesson is concentration risk.", "Slang",
     "What does YOLO mean in investing?"),
    ("Diamond hands", "Holding an investment through big drops without selling.", "Slang",
     "What does diamond hands mean?"),
    ("Paper hands", "Selling at the first sign of a drop. Panic selling.", "Slang", "What does paper hands mean?"),
    ("HODL", "A spelling of 'hold' that began as a typo. It means holding long term, mostly in crypto circles.",
     "Slang", "What does HODL mean?"),
    ("Meme stock", "A stock that became popular mainly through online hype rather than business strength. "
     "Prices can swing wildly.", "Slang", "What is a meme stock?"),
    ("Stonks", "A joking misspelling of 'stocks'.", "Slang", "What does stonks mean?"),
    ("Bag holder", "Someone stuck holding an investment that fell after they bought.", "Slang",
     "What does bag holder mean?"),
    ("Buy the dip", "Buying after a price drop. Nobody can tell in advance whether a drop is over.", "Slang",
     "What does buy the dip mean?"),
    ("Finfluencer", "A finance influencer on social media. Some are paid to promote products, so check for "
     "disclosed conflicts of interest.", "Slang", "What is a finfluencer?"),
    ("Pump and dump", "A fraud where hype pushes a price up so promoters can sell at the top and leave "
     "others with losses.", "Slang", "What is a pump and dump scam?"),
]


def filter_terms(query: str = "", group: str | None = None, terms: list | None = None) -> list[tuple]:
    """Terms matching the search text (in the term or its meaning) and the group, sorted A to Z."""
    rows = TERMS if terms is None else terms
    text = (query or "").strip().lower()
    out = [t for t in rows
           if (not group or group == "All" or t[2] == group)
           and (not text or text in t[0].lower() or text in t[1].lower())]
    return sorted(out, key=lambda t: t[0].lower())
