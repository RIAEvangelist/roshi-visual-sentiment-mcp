(function () {
  "use strict";

  var STORAGE_KEY = "roshi_locale";
  var SUPPORTED = ["en", "es", "fr", "de", "ja", "ko", "zh", "ar", "pt", "hi"];
  var RTL = { ar: true };
  var LABELS = {
    en: "English",
    es: "Español",
    fr: "Français",
    de: "Deutsch",
    ja: "日本語",
    ko: "한국어",
    zh: "中文",
    ar: "العربية",
    pt: "Português",
    hi: "हिन्दी"
  };

  var STRINGS = {
    en: {
      skip_to_content: "Skip to main content",
      nav_overview: "Overview",
      nav_arch: "Hybrid Engine & Schema",
      nav_tools: "MCP Tools & CLI",
      nav_privacy: "Privacy & Hosting",
      lang_label: "Language",
      menu_toggle: "Toggle navigation menu",
      hero_title: "Roshi's Visual Sentiment MCP",
      hero_subtitle: "100% local webcam & media facial emotion analysis for Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code, and custom local AI scripts.",
      arch_title: "Hybrid Local Engine & Multimodal Schema",
      tools_title: "MCP Tools, CLI & Local REST/SSE API",
      privacy_title: "Privacy, Camera Policy & Local Hosting",
      footer_local: "MIT License · Built locally for the Roshi & TWiN Ecosystem",
      locale_announced: "Language switched to English"
    },
    es: {
      skip_to_content: "Saltar al contenido principal",
      nav_overview: "Resumen",
      nav_arch: "Motor híbrido y esquema",
      nav_tools: "Herramientas MCP y CLI",
      nav_privacy: "Privacidad y alojamiento",
      lang_label: "Idioma",
      menu_toggle: "Alternar menú de navegación",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "Análisis facial emocional 100 % local por cámara web y multimedia para Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code y scripts locales de IA.",
      arch_title: "Motor local híbrido y esquema multimodal",
      tools_title: "Herramientas MCP, CLI y API REST/SSE local",
      privacy_title: "Privacidad, política de cámara y alojamiento local",
      footer_local: "Licencia MIT · Construido localmente para el ecosistema Roshi y TWiN",
      locale_announced: "Idioma cambiado a Español"
    },
    fr: {
      skip_to_content: "Aller au contenu principal",
      nav_overview: "Aperçu",
      nav_arch: "Moteur hybride et schéma",
      nav_tools: "Outils MCP et CLI",
      nav_privacy: "Confidentialité et hébergement",
      lang_label: "Langue",
      menu_toggle: "Basculer le menu de navigation",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "Analyse émotionnelle faciale 100 % locale par webcam et médias pour Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code et scripts IA locaux.",
      arch_title: "Moteur local hybride et schéma multimodal",
      tools_title: "Outils MCP, CLI et API REST/SSE locale",
      privacy_title: "Confidentialité, politique caméra et hébergement local",
      footer_local: "Licence MIT · Conçu localement pour l'écosystème Roshi & TWiN",
      locale_announced: "Langue changée en Français"
    },
    de: {
      skip_to_content: "Zum Hauptinhalt springen",
      nav_overview: "Übersicht",
      nav_arch: "Hybrid-Engine & Schema",
      nav_tools: "MCP-Tools & CLI",
      nav_privacy: "Datenschutz & Hosting",
      lang_label: "Sprache",
      menu_toggle: "Navigationsmenü umschalten",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "100 % lokale Webcam- & Medien-Emotionserkennung für Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code und lokale KI-Skripte.",
      arch_title: "Hybride lokale Engine & multimodales Schema",
      tools_title: "MCP-Tools, CLI & lokale REST/SSE-API",
      privacy_title: "Datenschutz, Kamerarichtlinie & lokales Hosting",
      footer_local: "MIT-Lizenz · Lokal entwickelt für das Roshi- & TWiN-Ökosystem",
      locale_announced: "Sprache auf Deutsch umgestellt"
    },
    ja: {
      skip_to_content: "メインコンテンツへ移動",
      nav_overview: "概要",
      nav_arch: "ハイブリッドエンジン＆スキーマ",
      nav_tools: "MCP ツール & CLI",
      nav_privacy: "プライバシー＆ホスティング",
      lang_label: "言語",
      menu_toggle: "ナビゲーションメニューを切り替え",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "Hermes・Antigravity・OpenClaw・goose・Claude Code・Codex・VS Code・ローカルAIスクリプト向けの100%ローカルWebカメラ＆メディア表情感情分析。",
      arch_title: "ハイブリッドローカルエンジン＆マルチモーダルスキーマ",
      tools_title: "MCP ツール・CLI・ローカル REST/SSE API",
      privacy_title: "プライバシー・カメラポリシー＆ローカルホスティング",
      footer_local: "MIT ライセンス · Roshi & TWiN エコシステム向けにローカル構築",
      locale_announced: "言語を日本語に切り替えました"
    },
    ko: {
      skip_to_content: "본문으로 건너뛰기",
      nav_overview: "개요",
      nav_arch: "하이브리드 엔진 및 스키마",
      nav_tools: "MCP 도구 및 CLI",
      nav_privacy: "개인정보 및 호스팅",
      lang_label: "언어",
      menu_toggle: "탐색 메뉴 토글",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code 및 로컬 AI 스크립트를 위한 100% 로컬 웹캠·미디어 표정 감정 분석.",
      arch_title: "하이브리드 로컬 엔진 및 멀티모달 스키마",
      tools_title: "MCP 도구, CLI 및 로컬 REST/SSE API",
      privacy_title: "개인정보, 카메라 정책 및 로컬 호스팅",
      footer_local: "MIT 라이선스 · Roshi & TWiN 생태계를 위해 로컬 구축",
      locale_announced: "언어가 한국어로 변경되었습니다"
    },
    zh: {
      skip_to_content: "跳到主要内容",
      nav_overview: "概览",
      nav_arch: "混合引擎与模式",
      nav_tools: "MCP 工具与 CLI",
      nav_privacy: "隐私与本地托管",
      lang_label: "语言",
      menu_toggle: "切换导航菜单",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "面向 Hermes、Antigravity、OpenClaw、goose、Claude Code、Codex、VS Code 与本地 AI 脚本的 100% 本地摄像头与媒体面部情绪分析。",
      arch_title: "混合本地引擎与多模态模式",
      tools_title: "MCP 工具、CLI 与本地 REST/SSE API",
      privacy_title: "隐私、摄像头策略与本地托管",
      footer_local: "MIT 许可证 · 为 Roshi & TWiN 生态本地构建",
      locale_announced: "语言已切换为中文"
    },
    ar: {
      skip_to_content: "تخطي إلى المحتوى الرئيسي",
      nav_overview: "نظرة عامة",
      nav_arch: "المحرك الهجين والمخطط",
      nav_tools: "أدوات MCP وسطر الأوامر",
      nav_privacy: "الخصوصية والاستضافة المحلية",
      lang_label: "اللغة",
      menu_toggle: "تبديل قائمة التنقل",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "تحليل مشاعر الوجه محلياً بنسبة 100% عبر الكاميرا والوسائط لـ Hermes وAntigravity وOpenClaw وgoose وClaude Code وCodex وVS Code.",
      arch_title: "المحرك المحلي الهجين والمخطط متعدد الوسائط",
      tools_title: "أدوات MCP وسطر الأوامر وواجهة REST/SSE المحلية",
      privacy_title: "الخصوصية وسياسة الكاميرا والاستضافة المحلية",
      footer_local: "رخصة MIT · مبني محلياً لمنظومة Roshi وTWiN",
      locale_announced: "تم تغيير اللغة إلى العربية"
    },
    pt: {
      skip_to_content: "Ir para o conteúdo principal",
      nav_overview: "Visão geral",
      nav_arch: "Motor híbrido e esquema",
      nav_tools: "Ferramentas MCP e CLI",
      nav_privacy: "Privacidade e hospedagem",
      lang_label: "Idioma",
      menu_toggle: "Alternar menu de navegação",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "Análise facial emocional 100% local via webcam e mídia para Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code e scripts locais de IA.",
      arch_title: "Motor local híbrido e esquema multimodal",
      tools_title: "Ferramentas MCP, CLI e API REST/SSE local",
      privacy_title: "Privacidade, política de câmera e hospedagem local",
      footer_local: "Licença MIT · Construído localmente para o ecossistema Roshi & TWiN",
      locale_announced: "Idioma alterado para Português"
    },
    hi: {
      skip_to_content: "मुख्य सामग्री पर जाएं",
      nav_overview: "सारांश",
      nav_arch: "हाइब्रिड इंजन और स्कीमा",
      nav_tools: "MCP टूल्स और CLI",
      nav_privacy: "गोपनीयता और स्थानीय होस्टिंग",
      lang_label: "भाषा",
      menu_toggle: "नेविगेशन मेनू टॉगल करें",
      hero_title: "Roshi Visual Sentiment MCP",
      hero_subtitle: "Hermes, Antigravity, OpenClaw, goose, Claude Code, Codex, VS Code और स्थानीय AI स्क्रिप्ट्स के लिए 100% स्थानीय वेबकैम व मीडिया भाव विश्लेषण।",
      arch_title: "हाइब्रिड स्थानीय इंजन और मल्टीमॉडल स्कीमा",
      tools_title: "MCP टूल्स, CLI और स्थानीय REST/SSE API",
      privacy_title: "गोपनीयता, कैमरा नीति और स्थानीय होस्टिंग",
      footer_local: "MIT लाइसेंस · Roshi और TWiN पारिस्थितिकी तंत्र के लिए स्थानीय रूप से निर्मित",
      locale_announced: "भाषा हिन्दी में बदली गई"
    }
  };

  function normalizeLocale(tag) {
    if (!tag) return "";
    var raw = String(tag).trim().replace(/_/g, "-");
    if (!raw) return "";
    try {
      if (typeof Intl !== "undefined" && typeof Intl.Locale === "function") {
        var loc = new Intl.Locale(raw);
        if (loc.language && SUPPORTED.indexOf(loc.language.toLowerCase()) !== -1) {
          return loc.language.toLowerCase();
        }
      }
    } catch (_) {}
    var base = raw.split("-")[0].toLowerCase();
    return SUPPORTED.indexOf(base) !== -1 ? base : "";
  }

  function resolveInitialLocale() {
    try {
      var params = new URLSearchParams(window.location.search || "");
      var qLang = normalizeLocale(params.get("lang"));
      if (qLang) return qLang;
    } catch (_) {}
    try {
      var saved = normalizeLocale(window.localStorage.getItem(STORAGE_KEY));
      if (saved) return saved;
    } catch (_) {}
    try {
      var navList = [];
      if (Array.isArray(navigator.languages)) navList = navList.concat(navigator.languages);
      if (navigator.language) navList.push(navigator.language);
      for (var i = 0; i < navList.length; i++) {
        var matched = normalizeLocale(navList[i]);
        if (matched) return matched;
      }
    } catch (_) {}
    return "en";
  }

  function applyLocale(code, announce) {
    var locale = normalizeLocale(code) || "en";
    var dict = STRINGS[locale] || STRINGS.en;
    document.documentElement.lang = locale;
    document.documentElement.dir = RTL[locale] ? "rtl" : "ltr";

    var nodes = document.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute("data-i18n");
      if (key && dict[key]) {
        nodes[i].textContent = dict[key];
      }
    }

    var toggleBtn = document.getElementById("nav-toggle");
    if (toggleBtn && dict.menu_toggle) {
      toggleBtn.setAttribute("aria-label", dict.menu_toggle);
    }

    var sel = document.getElementById("site-lang-select");
    if (sel) {
      if (!sel.options.length) {
        SUPPORTED.forEach(function (c) {
          var opt = document.createElement("option");
          opt.value = c;
          opt.textContent = LABELS[c] || c;
          sel.appendChild(opt);
        });
      }
      sel.value = locale;
      sel.setAttribute("aria-label", dict.lang_label || "Language");
    }

    if (announce) {
      var status = document.getElementById("site-live-status");
      if (status) {
        status.textContent = dict.locale_announced || ("Language: " + locale);
      }
    }
    return locale;
  }

  function initNavDrawer() {
    var btn = document.getElementById("nav-toggle");
    var links = document.getElementById("nav-links");
    if (!btn || !links) return;

    function setOpen(open) {
      links.classList.toggle("open", !!open);
      btn.setAttribute("aria-expanded", open ? "true" : "false");
    }

    btn.addEventListener("click", function () {
      var isOpen = btn.getAttribute("aria-expanded") === "true";
      setOpen(!isOpen);
    });

    links.addEventListener("click", function (ev) {
      if (ev.target && ev.target.tagName === "A") {
        setOpen(false);
      }
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && btn.getAttribute("aria-expanded") === "true") {
        setOpen(false);
        btn.focus();
      }
    });
  }

  function boot() {
    var initial = resolveInitialLocale();
    applyLocale(initial, false);

    var sel = document.getElementById("site-lang-select");
    if (sel) {
      sel.addEventListener("change", function () {
        var next = applyLocale(sel.value, true);
        try { window.localStorage.setItem(STORAGE_KEY, next); } catch (_) {}
      });
    }
    initNavDrawer();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
