# Environment Variables Setup

This application uses environment variables for sensitive configuration data. Follow these steps to set up your environment:

## 1. Copy the example file
`ash
cp .env.example .env
`

## 2. Edit the .env file with your actual credentials

### Required Variables:

- **TWILIO_ACCOUNT_SID**: Your Twilio Account SID (from Twilio Console)
- **TWILIO_AUTH_TOKEN**: Your Twilio Auth Token (from Twilio Console)  
- **TWILIO_PHONE_NUMBER**: Your Twilio phone number (e.g., +1234567890)
- **EMERGENCY_CONTACT**: Phone number to receive emergency alerts
- **GROQ_API_KEY**: Your Groq API key (for AI assistance features)
- **MONGODB_URI**: MongoDB connection string (default: mongodb://localhost:27017/)
- **MONGODB_DATABASE**: Database name (default: pp2)

## 3. Security Notes

- Never commit the .env file to version control
- The .env file is already included in .gitignore
- Use .env.example as a template for other developers
- Keep your credentials secure and rotate them regularly

## 4. Running the Application

The application will automatically load environment variables from the .env file when started.

