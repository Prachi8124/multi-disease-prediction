const body = document.body;
const cards = document.querySelectorAll('.prediction-card');

cards.forEach(card => {
  card.addEventListener('mouseenter', () => {
    if (card.classList.contains('diabetes')) {
      body.style.background = 'linear-gradient(135deg, #d4f2c6, #597c49)';
    } else if (card.classList.contains('heart')) {
      body.style.background = 'linear-gradient(135deg, #d8bcb9, #d8bcb9)';
    } else if (card.classList.contains('liver')) {
      body.style.background = 'linear-gradient(135deg, #dbe1c9, #dbe1c9)';
    } else if (card.classList.contains('breast')) {
      body.style.background = 'linear-gradient(135deg, #dac7d1, #dac7d1)';
    } else if (card.classList.contains('parkinson')) {
      body.style.background = 'linear-gradient(135deg, #bcc9ca, #bcc9ca)';
    }
  });
  card.addEventListener('mouseleave', () => {
    body.style.background = ''; // reset to default
  });
});

// Wait for the DOM to load
document.addEventListener('DOMContentLoaded', function () {
  const profileIcon = document.querySelector('.profile-icon');
  const dropdownMenu = document.querySelector('.dropdown-menu');

  if (profileIcon && dropdownMenu) {
    // Toggle dropdown on click
    profileIcon.addEventListener('click', function (e) {
      e.stopPropagation(); // prevent it from bubbling to the body
      dropdownMenu.style.display = dropdownMenu.style.display === 'block' ? 'none' : 'block';
    });

    // Hide dropdown when clicking outside
    document.addEventListener('click', function () {
      dropdownMenu.style.display = 'none';
    });

    // Prevent dropdown from closing when clicking inside it
    dropdownMenu.addEventListener('click', function (e) {
      e.stopPropagation();
    });
  }
});

function toggleDropdown() {
  const dropdown = document.getElementById("dropdownMenu");
  dropdown.style.display = dropdown.style.display === "block" ? "none" : "block";
}
window.addEventListener('click', function(e) {
  const profile = document.querySelector('.profile-dropdown');
  if (!profile.contains(e.target)) {
    document.getElementById("dropdownMenu").style.display = "none";
  }
});

