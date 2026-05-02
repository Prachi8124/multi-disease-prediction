document.addEventListener("DOMContentLoaded", () => {
    const themeSelector = document.getElementById("themeSelector");

    // Check saved theme in localStorage
    if(localStorage.getItem("theme") === "dark") {
        document.body.classList.add("dark-theme");
        if(themeSelector) themeSelector.value = "dark";
    }

    // Change theme when dropdown is updated
    if(themeSelector) {
        themeSelector.addEventListener("change", function() {
            if(this.value === "dark") {
                document.body.classList.add("dark-theme");
                localStorage.setItem("theme", "dark");
            } else {
                document.body.classList.remove("dark-theme");
                localStorage.setItem("theme", "light");
            }
        });
    }
});
