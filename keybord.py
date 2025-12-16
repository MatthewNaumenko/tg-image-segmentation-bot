from aiogram.types import ReplyKeyboardMarkup, \
                          KeyboardButton


btnHello = KeyboardButton("/go")
greet_kb = ReplyKeyboardMarkup(resize_keyboard=True).add(btnHello, '/name', '/help', '/start')