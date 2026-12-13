const uploadForm = document.querySelector("#upload-form");
const file = document.querySelector("#file");
const fileName = document.querySelector("#file-name");
const uploadMessage = document.querySelector("#upload-message");
const chatForm = document.querySelector("#chat-form");
const chatFeed = document.querySelector("#chat-feed");
const question = document.querySelector("#question");
const scope = document.querySelector("#document-scope");
const scopeLabel = document.querySelector("#scope-label");
const chatError = document.querySelector("#chat-error");
let submittedQuestion = "";

file.addEventListener("change", () => {
    fileName.textContent = file.files[0]?.name ?? "Elige un PDF";
    uploadMessage.replaceChildren();
});

document.querySelector("#documents-list").addEventListener("change", ({ target }) => {
    if (target.name !== "scope") return;
    scope.value = target.value;
    scopeLabel.textContent = target.dataset.label;
});

for (const suggestion of document.querySelectorAll("[data-question]")) {
    suggestion.addEventListener("click", () => {
        question.value = suggestion.dataset.question;
        question.focus();
    });
}

question.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (question.value.trim() && !chatForm.querySelector("button").disabled) {
        chatForm.requestSubmit();
    }
});

document.body.addEventListener("htmx:beforeRequest", (event) => {
    if (event.detail.elt !== chatForm) return;
    if (!question.value.trim()) {
        event.preventDefault();
        question.focus();
        return;
    }
    submittedQuestion = question.value;
    chatError.hidden = true;
});

document.body.addEventListener("htmx:afterSwap", ({ detail }) => {
    if (detail.target === uploadMessage && uploadMessage.querySelector("[data-uploaded]")) {
        uploadForm.reset();
        fileName.textContent = "Elige un PDF";
    }
    if (detail.target.id === "documents-list") {
        const choices = Array.from(detail.target.querySelectorAll("input[name=scope]"));
        const selected = choices.find((choice) => choice.value === scope.value) ?? choices[0];
        if (selected) {
            selected.checked = true;
            scope.value = selected.value;
            scopeLabel.textContent = selected.dataset.label;
        }
    }
    if (detail.target === chatFeed) {
        const turn = chatFeed.lastElementChild;
        if (!turn.hasAttribute("data-failed") && question.value === submittedQuestion) {
            question.value = "";
        }
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }
});

document.body.addEventListener("htmx:afterRequest", ({ detail }) => {
    if (!detail.failed) return;
    if (detail.elt === uploadForm) {
        uploadMessage.textContent = "No se pudo subir el archivo. Inténtalo de nuevo.";
    }
    if (detail.elt === chatForm) {
        chatError.textContent = "No se pudo enviar la pregunta. Inténtalo de nuevo.";
        chatError.hidden = false;
    }
});
