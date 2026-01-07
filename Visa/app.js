let currentLang = "en";

function changeLanguage(lang) {
  currentLang = lang;

  document.querySelectorAll("[data-i18n]").forEach(el => {
    const key = el.dataset.i18n;
    el.innerText = translations[lang][key];
  });

  const textarea = document.getElementById("output");
  textarea.placeholder = translations[lang].placeholder;
}

function toggleTheme(mode) {
  document.body.className = mode === "light" ? "light" : "";
}

function getBenefits() {
  const output = document.getElementById("output");

  if (currentLang === "ta") {
    output.value =
`உங்கள் கார்டின் அடிப்படையில் கிடைக்கக்கூடிய நன்மைகள்:

• உணவகங்களில் கேஷ்பேக்
• ஆன்லைன் ஷாப்பிங்கில் தள்ளுபடி
• பயண செலவுகளில் சேமிப்பு
• மாணவர்களுக்கு சிறப்பு சலுகைகள்

மேலும் விவரங்களுக்கு உங்கள் கார்டை பயன்படுத்தி பார்க்கவும்.`;
  } else {
    output.value =
`Benefits available based on your card:

• Cashback on dining
• Discounts on online shopping
• Travel expense savings
• Special offers for students

Use your card to explore more benefits.`;
  }
}

function toggleSettings() {
  const panel = document.getElementById("settingsPanel");
  panel.style.display = panel.style.display === "block" ? "none" : "block";
}

document.addEventListener("click", function (e) {
  const panel = document.getElementById("settingsPanel");
  const settings = document.querySelector(".settings");

  // Safety check (important)
  if (!panel || !settings) return;

  if (!panel.contains(e.target) && !settings.contains(e.target)) {
    panel.style.display = "none";
  }
});
