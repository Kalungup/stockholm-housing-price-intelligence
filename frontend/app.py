
import streamlit as st
import requests
import pandas as pd


# Application configuration
API_URL = "http://127.0.0.1:8000/explain"

st.set_page_config(
    page_title="Stockholm Housing Price Intelligence",
    page_icon="🏠",
    layout="centered"
)


# Application heading
st.title("🏠 Stockholm Housing Price Intelligence")

st.write(
    "Estimate property prices using a machine learning model."
)

st.caption(
    "Educational demonstration using a synthetic housing dataset."
)


# Property information form
st.subheader("Enter property details")

with st.form("property_form"):

    area = st.selectbox(
        "Location",
        [
            "Kista",
            "Solna",
            "Sundbyberg",
            "Stockholm",
            "Täby",
            "Sollentuna"
        ]
    )

    living_area_sqm = st.number_input(
        "Living area (m²)",
        min_value=1.0,
        max_value=1000.0,
        value=100.0
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=0,
        max_value=20,
        value=3
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=0,
        max_value=10,
        value=2
    )

    year_built = st.number_input(
        "Year built",
        min_value=1800,
        max_value=2100,
        value=2015
    )

    balcony = st.selectbox(
        "Balcony",
        ["Yes", "No", "Unknown"]
    )

    property_type = st.selectbox(
        "Property type",
        ["apartment", "house", "villa"]
    )

    submitted = st.form_submit_button(
        "Predict Property Price",
        type="primary"
    )


# Send data to FastAPI
if submitted:

    property_data = {
        "area": area,
        "living_area_sqm": living_area_sqm,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "year_built": year_built,
        "balcony": balcony,
        "property_type": property_type
    }

    try:
        with st.spinner("Calculating property price..."):

            response = requests.post(
                API_URL,
                json=property_data,
                timeout=15
            )

        if response.status_code == 200:

            result = response.json()

            predicted_price = result["predicted_price_sek"]
            baseline = result["baseline_sek"]
            contributions = result["contributions"]

            # Prediction result
            st.success("Prediction and explanation completed!")

            st.metric(
                label="Estimated Property Price",
                value=f"{predicted_price:,.0f} SEK"
            )

            # Explanation section
            st.subheader("Why did the model predict this price?")

            st.write(
                "The following contributions show how each "
                "transformed feature influences the prediction."
            )

            st.metric(
                label="Model baseline (intercept)",
                value=f"{baseline:,.0f} SEK"
            )

            # Convert contributions into a DataFrame
            contribution_df = pd.DataFrame(contributions)

            # Clean feature names for display
            contribution_df["feature"] = (
                contribution_df["feature"]
                .str.replace(r"^[^_]+__", "", regex=True)
            )

            # Contribution table
            st.write("### Individual feature contributions")

            st.dataframe(
                contribution_df,
                use_container_width=True,
                hide_index=True
            )

            # Contribution chart
            st.write("### Contribution chart")

            chart_data = contribution_df.set_index(
                "feature"
            )["contribution_sek"]

            st.bar_chart(chart_data)

            st.caption(
                "Positive values increase the prediction relative "
                "to the model baseline. Negative values decrease it."
            )

            # Submitted property information
            st.write("### Submitted property details")

            st.json(property_data)

        else:
            st.error(
                f"API error {response.status_code}: "
                f"{response.text}"
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Make sure the backend is running."
        )

    except requests.exceptions.Timeout:
        st.error("The prediction request timed out.")

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"Unexpected API response: {error}")
