"""Share-preview pictures (og:image, 1200 x 630 PNG) for game pages: the two teams, the kickoff, and for each outcome
the model's chance and Winner's odds. The model's value pick is highlighted. Drawn with Pillow and the bundled Inter
font (static/fonts, SIL Open Font License)."""
import io, os
from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 630
HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, 'static', 'fonts', 'Inter.ttf')
LOGO = os.path.join(HERE, 'static', 'images', 'logo.png')
BG, CARD, LINE = '#121211', '#1c1c1b', '#2e2e2b'
INK, INK2, MUTED = '#f0efec', '#c3c2b7', '#9a998f'
ACCENT, ACCENT_SOFT, BAR = '#3987e5', '#16263a', '#3a3a37'
_FONTS = {}


def font(size, weight='Regular'):
    key = (size, weight)
    if key not in _FONTS:
        f = ImageFont.truetype(FONT, size)
        f.set_variation_by_name(weight)
        _FONTS[key] = f
    return _FONTS[key]


def fit(draw, text, max_w, size, weight, min_size=28):
    """The biggest font (down to min_size) at which text fits max_w; cut with an ellipsis if even that is too wide."""
    while size > min_size and draw.textlength(text, font=font(size, weight)) > max_w:
        size -= 2
    f = font(size, weight)
    if draw.textlength(text, font=f) > max_w:
        while text and draw.textlength(text + '…', font=f) > max_w:
            text = text[:-1]
        text = text.rstrip() + '…'
    return text, f


def game_card(home, away, league, kickoff, prob, odds, picked):
    """kickoff: naive Israel datetime. prob: 3 model probabilities (0-1 or None), odds: 3 Winner odds, picked: 3 bools."""
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    pad = 64

    # header: logo, site name, league and kickoff
    try:
        logo = Image.open(LOGO).convert('RGBA').resize((48, 48), Image.LANCZOS)
        im.paste(logo, (pad, 48), logo)
    except OSError:
        pass
    d.text((pad + 62, 72), 'AI Sport Better', font=font(30, 'Bold'), fill=INK, anchor='lm')
    when = kickoff.strftime('%a %d %b, %H:%M') + ' Israel time' if kickoff else ''
    info, f = fit(d, ' · '.join(x for x in (league, when) if x), 640, 26, 'Medium', 20)
    d.text((W - pad, 72), info, font=f, fill=MUTED, anchor='rm')

    # teams
    half = (W - 2 * pad - 90) / 2
    one_line = all(d.textlength(t, font=font(44, 'Bold')) <= half for t in (home, away))
    if one_line:                    # "Home vs Away" on one line
        h_txt, hf = fit(d, home, half, 64, 'Bold', 44)
        a_txt, af = fit(d, away, half, 64, 'Bold', 44)
        size = min(hf.size, af.size)
        d.text((W / 2 - 45, 196), h_txt, font=font(size, 'Bold'), fill=INK, anchor='rm')
        d.text((W / 2, 196), 'vs', font=font(34, 'Medium'), fill=MUTED, anchor='mm')
        d.text((W / 2 + 45, 196), a_txt, font=font(size, 'Bold'), fill=INK, anchor='lm')
    else:                           # long names: one team per line
        h_txt, hf = fit(d, home, W - 2 * pad - 80, 46, 'Bold', 30)
        a_txt, af = fit(d, away, W - 2 * pad - 80, 46, 'Bold', 30)
        size = min(hf.size, af.size)
        d.text((W / 2, 160), h_txt, font=font(size, 'Bold'), fill=INK, anchor='mm')
        d.text((W / 2, 205), 'vs', font=font(26, 'Medium'), fill=MUTED, anchor='mm')
        d.text((W / 2, 250), a_txt, font=font(size, 'Bold'), fill=INK, anchor='mm')

    # three outcome boxes
    gap, top, bh = 24, 296, 222
    bw = (W - 2 * pad - 2 * gap) / 3
    labels = [f'{home} win', 'Draw', f'{away} win']
    for i in range(3):
        x0 = pad + i * (bw + gap)
        x1 = x0 + bw
        pick = bool(picked[i])
        d.rounded_rectangle((x0, top, x1, top + bh), 18, fill=ACCENT_SOFT if pick else CARD,
                            outline=ACCENT if pick else LINE, width=3 if pick else 2)
        lab = labels[i] if d.textlength(labels[i], font=font(24, 'SemiBold')) <= bw - 48 else ('Home win', 'Draw', 'Away win')[i]
        lab, lf = fit(d, lab, bw - 48, 26, 'SemiBold', 24)
        d.text((x0 + 24, top + 40), lab, font=lf, fill=INK2, anchor='lm')
        p = prob[i]
        d.text((x0 + 24, top + 108), f'{p * 100:.0f}%' if p is not None else '–', font=font(64, 'Bold'), fill=INK, anchor='lm')
        o = odds[i]
        d.text((x1 - 24, top + 112), f'odds {o:.2f}' if o else '', font=font(26, 'Medium'), fill=MUTED, anchor='rm')
        # chance bar
        by = top + 160
        d.rounded_rectangle((x0 + 24, by, x1 - 24, by + 10), 5, fill=BAR)
        if p:
            d.rounded_rectangle((x0 + 24, by, x0 + 24 + max(10, (bw - 48) * min(p, 1)), by + 10), 5, fill=ACCENT)
        if pick:
            d.text((x0 + 24, top + 196), 'Value pick', font=font(22, 'Bold'), fill=ACCENT, anchor='lm')
        else:
            d.text((x0 + 24, top + 196), 'Model chance', font=font(22, 'Regular'), fill=MUTED, anchor='lm')

    # footer
    d.text((pad, H - 52), 'aisportbetter.com', font=font(26, 'SemiBold'), fill=INK, anchor='lm')
    d.text((W - pad, H - 52), 'AI prediction vs Winner odds, updated every 3 hours', font=font(24, 'Regular'),
           fill=MUTED, anchor='rm')

    out = io.BytesIO()
    im.save(out, 'PNG', optimize=True)
    return out.getvalue()
